"""Core unit, stability, accuracy alignment, and tracking continuity tests for YoLoEx."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from yolobase.config import BASE_DIR
from yolobase.inference import (
    TRT_AVAILABLE,
    PyTorchFastEngine,
    TensorRTEngine,
    UltralyticsEngine,
)
from yolobase.ingest import SyntheticTrafficPool
from yolobase.native import NATIVE_AVAILABLE, NATIVE_COMPILER, create_frame_hub, create_stream_engine


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, 0:1], b[:, 0:1].T)
    y1 = np.maximum(a[:, 1:2], b[:, 1:2].T)
    x2 = np.minimum(a[:, 2:3], b[:, 2:3].T)
    y2 = np.minimum(a[:, 3:4], b[:, 3:4].T)
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def test_msvc_native_coexistence_with_torch_and_scipy():
    """Verify MSVC C++20 extension loads cleanly alongside torch, torchvision, cv2, scipy, tensorrt."""
    assert NATIVE_AVAILABLE, "yolobase_native must be compiled and loadable"
    assert NATIVE_COMPILER == "MSVC", f"Expected MSVC compiler on Windows, got {NATIVE_COMPILER}"

    import cv2  # noqa: F401
    import scipy.optimize  # noqa: F401
    import torchvision  # noqa: F401
    from yolobase.native import yolobase_native

    assert yolobase_native.COMPILER == "MSVC"


def test_native_frame_hub_concurrent_30_streams():
    """Stress-test 30 concurrent producer threads pushing into NativeFrameHub while packing batches."""
    hub, is_native = create_frame_hub(30, 480, 640, 3, use_native=True)
    assert is_native

    stop = threading.Event()
    errors: list[Exception] = []

    def producer(slot: int):
        frame = np.full((480, 640, 3), slot + 10, dtype=np.uint8)
        fid = 0
        try:
            while not stop.is_set():
                fid += 1
                hub.push_frame(slot, frame, fid, time.perf_counter())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=producer, args=(i,), daemon=True) for i in range(30)]
    for t in threads:
        t.start()

    dst = np.empty((30, 480, 640, 3), dtype=np.uint8)
    total_packed = 0
    for _ in range(40):
        cnt, slots, fids, ts = hub.pack_batch(dst, 30, True)
        total_packed += cnt
        for b in range(cnt):
            expected_val = int(slots[b]) + 10
            assert dst[b, 0, 0, 0] == expected_val
            assert dst[b, -1, -1, -1] == expected_val
        time.sleep(0.002)

    stop.set()
    for t in threads:
        t.join(timeout=2)

    assert not errors
    assert total_packed > 100


def test_native_bytetrack_occlusion_recovery():
    """Verify C++20 ByteTrack keeps identical track_id across a 5-frame occlusion + low-conf recovery."""
    from yolobase.native import yolobase_native

    tracker = yolobase_native.NativeByteTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.15,
        new_track_thresh=0.50,
        track_buffer=15,
        match_thresh=0.80,
    )

    # Smoothly moving vehicle: vx = +4 px/frame, vy = +2 px/frame
    x, y, w, h = 100.0, 120.0, 60.0, 40.0
    initial_id = None
    for f in range(1, 25):
        x += 4.0
        y += 2.0
        if 10 <= f <= 14:
            # 5-frame full occlusion (0 detections)
            dets = np.empty((0, 6), dtype=np.float32)
        elif f == 15:
            # Reappears with low confidence (tests ByteTrack 2-stage low-score association)
            dets = np.array([[x, y, x + w, y + h, 0.30, 2.0]], dtype=np.float32)
        else:
            dets = np.array([[x, y, x + w, y + h, 0.85, 2.0]], dtype=np.float32)

        out = tracker.update(dets)
        if f == 1:
            assert len(out) == 1
            initial_id = int(out[0, 0])
        elif f >= 16:
            assert len(out) == 1
            assert int(out[0, 0]) == initial_id, f"ID fragmented at frame {f}: got {int(out[0,0])}, expected {initial_id}"


def test_native_kinematics_velocity_acceleration_and_headway():
    """Verify C++20 kinematics computes non-zero velocity, real acceleration, and preceding_id headway."""
    engine, is_native = create_stream_engine(use_native=True, max_streams=2, frame_w=640, frame_h=480)
    assert is_native

    ts = 100.0
    # Two cars in the same lane (cx=320): car A ahead (y=180), car B behind (y=280) accelerating
    y_a, y_b = 180.0, 280.0
    vy_b = 2.0
    last_accel = 0.0
    last_prec = -1
    last_hw = 0.0

    for step in range(25):
        ts += 1.0 / 30.0
        y_a += 2.0
        vy_b += 0.35  # accelerating!
        y_b += vy_b
        dets = np.array(
            [
                [295.0, y_a, 345.0, y_a + 40.0, 0.90, 2.0],
                [295.0, y_b, 345.0, y_b + 40.0, 0.90, 2.0],
            ],
            dtype=np.float32,
        )
        slots = np.array([0], dtype=np.int32)
        timestamps = np.array([ts], dtype=np.float64)
        offsets = np.array([0, 2], dtype=np.int32)
        out_off, items_f32, items_i32, summaries = engine.process_batch(slots, timestamps, offsets, dets)
        if step >= 10 and len(items_f32) == 2:
            # Find car B (larger y1)
            b_idx = int(np.argmax(items_f32[:, 1]))
            last_accel = float(items_f32[b_idx, 7])
            last_prec = int(items_i32[b_idx, 3])
            last_hw = float(items_f32[b_idx, 8])

    assert last_accel > 0.1, f"Expected positive real acceleration, got {last_accel}"
    assert last_prec > 0, f"Expected valid preceding_id, got {last_prec}"
    assert last_hw > 0.0, f"Expected positive space headway, got {last_hw}"


def test_pytorch_fast_accuracy_matches_ultralytics():
    """Verify PyTorchFastEngine detections match UltralyticsEngine baseline with high IoU."""
    model_path = str(BASE_DIR / "models" / "yolo11n.pt")
    pool = SyntheticTrafficPool(num_streams=1, width=640, height=480, vehicles_per_stream=5)
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    pool._render_frame(0, 0.05, frame)
    batch = torch.from_numpy(frame[None, ...].copy())

    ref_eng = UltralyticsEngine(model_path, imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=1)
    fast_eng = PyTorchFastEngine(model_path, imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=1)

    ref_res = ref_eng.infer_batch(batch, 1)
    fast_res = fast_eng.infer_batch(batch, 1)

    assert len(ref_res.flat_dets) >= 2, f"Synthetic traffic frame should yield real YOLO detections, got {len(ref_res.flat_dets)}"
    assert len(fast_res.flat_dets) >= 2

    iou = _box_iou_matrix(ref_res.flat_dets[:, :4], fast_res.flat_dets[:, :4])
    best_ious = iou.max(axis=1)
    mean_iou = float(best_ious.mean())
    assert mean_iou > 0.94, f"PyTorchFastEngine diverged from Ultralytics baseline: mean IoU={mean_iou:.4f}"


@pytest.mark.skipif(not TRT_AVAILABLE, reason="TensorRT not installed")
def test_tensorrt_accuracy_matches_ultralytics():
    """Verify TensorRTEngine FP16 detections match UltralyticsEngine baseline."""
    model_path = str(BASE_DIR / "models" / "yolo11n.pt")
    cache_dir = str(BASE_DIR / "models" / "cache")
    pool = SyntheticTrafficPool(num_streams=1, width=640, height=480, vehicles_per_stream=5)
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    pool._render_frame(0, 0.05, frame)
    batch = torch.from_numpy(frame[None, ...].copy())

    ref_eng = UltralyticsEngine(model_path, imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=1)
    trt_eng = TensorRTEngine(model_path, cache_dir=cache_dir, imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=30)

    ref_res = ref_eng.infer_batch(batch, 1)
    trt_res = trt_eng.infer_batch(batch, 1)

    assert len(trt_res.flat_dets) >= 2
    iou = _box_iou_matrix(ref_res.flat_dets[:, :4], trt_res.flat_dets[:, :4])
    mean_iou = float(iou.max(axis=1).mean())
    assert mean_iou > 0.94, f"TensorRTEngine diverged from Ultralytics baseline: mean IoU={mean_iou:.4f}"


def test_native_kalman_predict_only_and_strided_batch():
    """Verify C++20 predict_only() smoothly advances tracks on skipped detection frames."""
    engine, is_native = create_stream_engine(use_native=True, max_streams=2, frame_w=640, frame_h=480)
    assert is_native

    ts = 10.0
    x, y = 120.0, 150.0
    tid_ref = None
    for step in range(12):
        ts += 1.0 / 30.0
        x += 5.0
        y += 3.0
        slots = np.array([0], dtype=np.int32)
        timestamps = np.array([ts], dtype=np.float64)
        if step >= 3 and (step % 2 == 1):
            # Predict-only step (no GPU detection!)
            offsets = np.array([0, 0], dtype=np.int32)
            dets = np.empty((0, 6), dtype=np.float32)
            flags = np.array([1], dtype=np.uint8)
        else:
            offsets = np.array([0, 1], dtype=np.int32)
            dets = np.array([[x, y, x + 60.0, y + 40.0, 0.90, 2.0]], dtype=np.float32)
            flags = np.array([0], dtype=np.uint8)

        out_off, items_f32, items_i32, _ = engine.process_batch_with_flags(slots, timestamps, offsets, dets, flags)
        assert len(items_i32) == 1
        if step == 0:
            tid_ref = int(items_i32[0, 0])
        else:
            assert int(items_i32[0, 0]) == tid_ref
            # Predicted box should stay close to true moving position
            assert abs(float(items_f32[0, 0]) - x) < 12.0


def test_gpu_roi_crop_preserves_full_frame_coordinates():
    """Verify GPU ROI cropping remaps detection boxes accurately back to full 640x480 coordinates."""
    model_path = str(BASE_DIR / "models" / "yolo11n.pt")
    pool = SyntheticTrafficPool(num_streams=1, width=640, height=480, vehicles_per_stream=5)
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    pool._render_frame(0, 0.05, frame)
    batch = torch.from_numpy(frame[None, ...].copy())

    full_eng = PyTorchFastEngine(model_path, imgsz=640, roi=[0.0, 0.0, 1.0, 1.0], max_batch=1)
    roi_eng = PyTorchFastEngine(model_path, imgsz=640, roi=[0.12, 0.0, 0.92, 1.0], max_batch=1)

    r_full = full_eng.infer_batch(batch, 1)
    r_roi = roi_eng.infer_batch(batch, 1)
    assert len(r_roi.flat_dets) >= 2
    iou = _box_iou_matrix(r_roi.flat_dets[:, :4], r_full.flat_dets[:, :4])
    assert float(iou.max(axis=1).mean()) > 0.85


def test_training_nwd_and_cwd_losses():
    """Verify NWD small-object loss and CWD distillation loss produce finite gradients."""
    from training.nwd_loss import bbox_nwd
    from training.train_road import ChannelWiseKDLoss

    pred = torch.tensor([[10.0, 10.0, 24.0, 22.0], [100.0, 100.0, 180.0, 160.0]], requires_grad=True)
    target = torch.tensor([[11.0, 10.5, 25.0, 22.5], [100.0, 100.0, 180.0, 160.0]])
    sim = bbox_nwd(pred, target, constant=12.8)
    assert sim[1].item() > 0.999
    assert 0.8 < sim[0].item() < 1.0
    loss = (1.0 - sim).mean()
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    cwd = ChannelWiseKDLoss(temperature=4.0)
    s_feat = torch.randn(2, 64, 20, 20, requires_grad=True)
    t_feat = torch.randn(2, 128, 20, 20)
    kd = cwd(s_feat, t_feat)
    kd.backward()
    assert torch.isfinite(kd) and s_feat.grad is not None


def test_holistic_rider_vehicle_box_fusion():
    """Verify Rider + MotorBike/Bike/Tricycle boxes fuse into single holistic boxes while walkers stay Person."""
    from training.taxonomy import BIKE_ID, CAR_ID, MOTORBIKE_ID, PERSON_ID, Box, fuse_riders_and_vehicles

    boxes = [
        # Explicit rider sitting atop a motorbike -> should fuse into MotorBike union box
        Box(MOTORBIKE_ID, 0.20, 0.50, 0.30, 0.70),
        Box(PERSON_ID, 0.21, 0.38, 0.29, 0.58, is_explicit_rider=True),
        # Implicit pedestrian clearly riding a bicycle -> should fuse into Bike union box
        Box(BIKE_ID, 0.50, 0.55, 0.58, 0.72),
        Box(PERSON_ID, 0.51, 0.43, 0.57, 0.62, is_explicit_rider=False),
        # Seated driver inside a car -> should be dropped
        Box(CAR_ID, 0.70, 0.45, 0.90, 0.70),
        Box(PERSON_ID, 0.75, 0.48, 0.82, 0.58, is_explicit_rider=True),
        # Walking pedestrian far from any two-wheeler -> must remain Person
        Box(PERSON_ID, 0.05, 0.40, 0.10, 0.65, is_explicit_rider=False),
    ]
    fused, stats = fuse_riders_and_vehicles(boxes)
    assert stats["fused_explicit_riders"] == 1
    assert stats["fused_implicit_riders"] == 1
    assert stats["dropped_inside_vehicle"] == 1

    by_cls = {b.cls_id: b for b in fused}
    assert len(fused) == 4
    assert set(by_cls.keys()) == {PERSON_ID, CAR_ID, MOTORBIKE_ID, BIKE_ID}
    # MotorBike union box must enclose rider top (0.38) and bike bottom (0.70)
    assert abs(by_cls[MOTORBIKE_ID].y1 - 0.38) < 1e-6
    assert abs(by_cls[MOTORBIKE_ID].y2 - 0.70) < 1e-6
    # Bike union box must enclose rider top (0.43) and bike bottom (0.72)
    assert abs(by_cls[BIKE_ID].y1 - 0.43) < 1e-6
    assert abs(by_cls[BIKE_ID].y2 - 0.72) < 1e-6


def test_yolo26_end2end_inference_matches_ultralytics():
    """Verify YOLO26 native NMS-free (end2end) models work in PyTorchFastEngine & TensorRTEngine."""
    model_path = BASE_DIR / "models" / "yolo26s.pt"
    if not model_path.exists():
        pytest.skip("yolo26s.pt not downloaded yet")

    pool = SyntheticTrafficPool(num_streams=1, width=640, height=480, vehicles_per_stream=5)
    frame = np.empty((480, 640, 3), dtype=np.uint8)
    pool._render_frame(0, 0.05, frame)
    batch = torch.from_numpy(frame[None, ...].copy())

    ref_eng = UltralyticsEngine(str(model_path), imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=1)
    fast_eng = PyTorchFastEngine(str(model_path), imgsz=640, conf_threshold=0.25, iou_threshold=0.45, max_batch=1)
    assert fast_eng._end2end is True

    ref_res = ref_eng.infer_batch(batch, 1)
    fast_res = fast_eng.infer_batch(batch, 1)
    assert len(ref_res.flat_dets) >= 1
    assert len(fast_res.flat_dets) >= 1
    iou = _box_iou_matrix(ref_res.flat_dets[:, :4], fast_res.flat_dets[:, :4])
    assert float(iou.max(axis=1).mean()) > 0.90

    if TRT_AVAILABLE:
        trt_eng = TensorRTEngine(
            str(model_path),
            cache_dir=str(BASE_DIR / "models" / "cache"),
            imgsz=640,
            precision="fp16",
            conf_threshold=0.25,
            max_batch=8,
        )
        assert trt_eng._end2end is True
        trt_res = trt_eng.infer_batch(batch, 1)
        assert len(trt_res.flat_dets) >= 1
        iou_trt = _box_iou_matrix(ref_res.flat_dets[:, :4], trt_res.flat_dets[:, :4])
        assert float(iou_trt.max(axis=1).mean()) > 0.90


