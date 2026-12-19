"""Core unit, stability, accuracy alignment, and tracking continuity tests for YoLoEx."""

from __future__ import annotations

import threading
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

from yolobase.config import BASE_DIR, AppConfig, StreamSpec
from yolobase.inference import (
    TRT_AVAILABLE,
    PyTorchFastEngine,
    TensorRTEngine,
    UltralyticsEngine,
)
from yolobase.ingest import SyntheticTrafficPool
from yolobase.native import NATIVE_AVAILABLE, NATIVE_COMPILER, create_frame_hub, create_stream_engine
from yolobase.pipeline import YoloPipeline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA frame hub")
def test_nv12_cuda_pack_matches_cpu_and_preserves_latest_slot_order():
    av = pytest.importorskip("av")
    pytest.importorskip("cupy")
    from yolobase.ingest.cuda_frames import CudaFrameHub

    h, w = 108, 192
    rng = np.random.default_rng(31)
    raw = rng.integers(16, 236, (h + h // 2, w), dtype=np.uint8)
    cpu = av.VideoFrame.from_ndarray(raw, format="nv12").reformat(format="yuv420p")
    expected = cv2.resize(cpu.to_ndarray(format="bgr24"), (128, 72), interpolation=cv2.INTER_AREA)
    hub = CudaFrameHub(3, 72, 128)
    surface = torch.from_numpy(raw).cuda()
    hub.push_frame(2, torch.zeros_like(surface), 3, 1.0)
    hub.push_frame(1, surface, 4, 2.0)
    hub.push_frame(2, surface, 5, 3.0)
    assert hub.ready_count() == 2
    preview, fid, _ = hub.read_latest(2)
    np.testing.assert_array_equal(preview, expected)
    assert fid == 5 and hub.ready_count() == 2

    destination = torch.empty((1, 72, 128, 3), dtype=torch.uint8, device="cuda")
    for slot, fid, stamp in [(2, 5, 3.0), (1, 4, 2.0)]:
        count, slots, fids, ts = hub.pack_batch(destination, 1)
        assert (count, slots.tolist(), fids.tolist(), ts.tolist()) == (1, [slot], [fid], [stamp])
        np.testing.assert_array_equal(destination[0].cpu().numpy(), expected)
    assert hub.ready_count() == 0

    # Software-decoded CPU images and NVDEC surfaces may share a single TRT batch.
    host_bgr = np.ascontiguousarray(255 - expected)
    hub.push_frame(0, host_bgr, 6, 4.0)
    hub.push_frame(2, surface, 7, 5.0)
    mixed = torch.empty((2, 72, 128, 3), dtype=torch.uint8, device="cuda")
    count, slots, _, _ = hub.pack_batch(mixed, 2)
    assert count == 2 and slots.tolist() == [0, 2]
    np.testing.assert_array_equal(mixed.cpu().numpy(), np.stack((host_bgr, expected)))


def test_nvdec_mode_rejects_incompatible_service_config():
    cfg = AppConfig()
    cfg.ingest.decoder = "nvdec"
    with pytest.raises(ValueError, match="requires RTSP"):
        YoloPipeline(cfg).start()


def test_nvdec_limits_by_presentation_time_across_bursts_and_reconnects():
    from yolobase.ingest.nvdec_source import MediaPublishClock

    for input_fps in (30, 60):
        clock = MediaPublishClock(30)
        accepted = sum(clock.accept(i-12, 1/input_fps, 10+(i//8)*8/input_fps)
                       for i in range(5*input_fps))
        assert abs(accepted - 150) <= 1
        assert clock.accept(-12, 1/input_fps, 20)
    clock = MediaPublishClock(30)
    assert sum(clock.accept(None, 0, 10+i/60) for i in range(300)) in (150, 151)


@pytest.mark.parametrize("mode", ["rtsp", "video_file"])
@pytest.mark.parametrize("thread_limit", [None, 1])
def test_decoder_threads_reach_ffmpeg_open(monkeypatch, mode, thread_limit):
    cfg = AppConfig()
    cfg.ingest.mode = mode
    cfg.ingest.decoder_threads = thread_limit
    cfg.ingest.streams = [StreamSpec(id="cam1", url="example")]
    pipeline = YoloPipeline(cfg)
    pipeline._init_sources(1, 640, 480, 30)

    capture = MagicMock()
    monkeypatch.setattr(cv2, "VideoCapture", capture)
    assert pipeline._custom_sources[0]._open() is capture.return_value
    url, backend, *options = capture.call_args.args
    assert (url, backend) == ("example", cv2.CAP_FFMPEG)
    pairs = dict(zip(options[0][::2], options[0][1::2])) if options else {}
    assert pairs.get(cv2.CAP_PROP_N_THREADS) == thread_limit
    if mode == "rtsp":
        assert pairs[cv2.CAP_PROP_READ_TIMEOUT_MSEC] == 5000


@pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native extension required for threaded tracking")
@pytest.mark.parametrize("strided", [False, True])
def test_parallel_tracker_matches_serial_with_partial_and_repeated_slots(strided):
    from yolobase.native.parallel import track_batch

    serial, _ = create_stream_engine(max_streams=4)
    parallel, _ = create_stream_engine(max_streams=4)
    batches = [[3, 1, 0, 2], [1], [0, 1, 0], [3, 2, 1], [2, 3, 0, 1]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for step, batch in enumerate(batches):
            slots = np.array(batch, dtype=np.int32)
            times = 100.0 + step + np.arange(len(batch), dtype=np.float64) * 0.01
            counts = np.array([(slot + step) % 3 for slot in slots], dtype=np.int32)
            offsets = np.zeros(len(batch) + 1, dtype=np.int32)
            np.cumsum(counts, out=offsets[1:])
            rows = [[j * 50 + step, 10, j * 50 + step + 20, 40, 0.9, 1] for count in counts for j in range(count)]
            dets = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
            flags = np.asarray(slots % 2 == step % 2, np.uint8) if strided else None
            expected = (serial.process_batch_with_flags(slots, times, offsets, dets, flags)
                        if strided else serial.process_batch(slots, times, offsets, dets))
            actual = track_batch(parallel, pool, 2, slots, times, offsets, dets, flags)
            for got, want in zip(actual, expected):
                np.testing.assert_array_equal(got, want)


def test_rtsp_publish_clock_handles_jitter_fast_source_and_outage():
    from yolobase.ingest.rtsp_source import PublishClock

    for input_fps in (15, 25, 30, 60):
        clock = PublishClock(1 / 30)
        arrivals = 100 + np.arange(10 * input_fps) / input_fps
        arrivals[::2] += 0.003
        assert abs(sum(clock.accept(t) for t in arrivals) - 10 * min(30, input_fps)) <= 1
        assert sum(clock.accept(200.0) for _ in range(30)) <= 2


def test_postprocess_overlaps_next_batch_and_drains_in_order(monkeypatch):
    pipe = YoloPipeline(AppConfig(), plugins=[])
    first_post_started = threading.Event()
    second_batch_ready = threading.Event()
    completed = []

    def detect():
        yield 0
        assert first_post_started.wait(2)
        second_batch_ready.set()
        yield 1

    def post(batch, pool, workers):
        if batch == 0:
            first_post_started.set()
            assert second_batch_ready.wait(2)
        completed.append(batch)

    monkeypatch.setattr(pipe, "_detected_batches", detect)
    monkeypatch.setattr(pipe, "_complete_batch", post)
    pipe._inference_loop()
    assert completed == [0, 1]


def test_rtsp_read_counters_include_frames_skipped_before_resize(monkeypatch):
    from yolobase.ingest.rtsp_source import OpenCVStreamSource

    src = OpenCVStreamSource(0, "cam1", "cam1", "unused", width=16, height=16)
    cap = MagicMock()
    cap.read.return_value = (True, np.zeros((16, 16, 3), np.uint8))
    monkeypatch.setattr(src, "_open", lambda: cap)
    arrivals = iter([100.0, 100.02, 100.021, 100.07])
    monkeypatch.setattr(time, "perf_counter", lambda: next(arrivals))

    def publish(slot, frame, frame_id, timestamp):
        if frame_id == 3:
            src._stop_event.set()

    src._run(publish)
    status = src.get_status()
    assert (status.frames_read, status.frames_rate_limited, status.frames_produced) == (4, 1, 3)
    cap.release.assert_called_once()


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, 0:1], b[:, 0:1].T)
    y1 = np.maximum(a[:, 1:2], b[:, 1:2].T)
    x2 = np.minimum(a[:, 2:3], b[:, 2:3].T)
    y2 = np.minimum(a[:, 3:4], b[:, 3:4].T)
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def test_native_coexistence_with_torch_and_scipy():
    """Load the native extension alongside the inference dependencies."""
    assert NATIVE_AVAILABLE, "yolobase_native must be compiled and loadable"
    if sys.platform == "win32":
        assert NATIVE_COMPILER == "MSVC", f"Expected MSVC compiler on Windows, got {NATIVE_COMPILER}"

    import cv2  # noqa: F401
    import scipy.optimize  # noqa: F401
    import torchvision  # noqa: F401
    from yolobase.native import yolobase_native

    assert yolobase_native.COMPILER == NATIVE_COMPILER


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


def test_traffic_plugin_geometry_and_on_demand_overlay():
    """Verify boxes include frame dimensions + bbox_norm and server overlay renders non-destructively."""
    from yolobase.plugins.base import StreamFrameResult, TrackedObject
    from yolobase.plugins.traffic import TrafficAnalyticsPlugin

    plugin = TrafficAnalyticsPlugin()
    plugin.on_start(["cam01"])
    plugin.on_batch_results([
        StreamFrameResult(
            slot_idx=0,
            stream_id="cam01",
            frame_id=7,
            timestamp_s=1.0,
            timestamp_ms=1000,
            objects=[
                TrackedObject(
                    track_id=12,
                    class_id=2,
                    class_name="car",
                    bbox=[128.0, 144.0, 384.0, 360.0],
                    confidence=0.87,
                    speed_kmh=42.6,
                )
            ],
            vehicle_count=1,
            entry_count=1,
            exit_count=0,
            flow_per_min=12.0,
            avg_speed_kmh=42.6,
            max_speed_kmh=42.6,
            frame_width=1280,
            frame_height=720,
        )
    ])
    snap = plugin.get_stream_boxes("cam01")
    assert snap is not None
    assert snap["frame_width"] == 1280 and snap["frame_height"] == 720
    assert len(snap["boxes"]) == 1
    b = snap["boxes"][0]
    assert b["class_name"] == "car" and b["speed"] == 42.6
    assert b["bbox_norm"] == [0.1, 0.2, 0.3, 0.5]

    raw = np.zeros((720, 1280, 3), dtype=np.uint8)
    drawn = YoloPipeline.draw_boxes_overlay(raw, snap)
    assert raw.sum() == 0, "draw_boxes_overlay must not mutate the source frame"
    assert drawn.shape == raw.shape and drawn.sum() > 0, "Overlay should draw visible boxes and labels"

    # Verify get_preview_jpeg caches raw and overlay=True independently without mutating hub frames
    cfg = AppConfig()
    cfg.ingest.width, cfg.ingest.height = 1280, 720
    pipe = YoloPipeline(cfg, plugins=[plugin])
    pipe._stream_ids = ["cam01"]
    pipe._stream_id_to_slot = {"cam01": 0}
    hub = MagicMock()
    hub.read_latest.return_value = (raw, 7, 1.0)
    pipe._hub = hub

    jpg_raw = pipe.get_preview_jpeg("cam01", overlay=False)
    jpg_ovl = pipe.get_preview_jpeg("cam01", overlay=True)
    assert jpg_raw is not None and jpg_raw[:3] == b"\xff\xd8\xff"
    assert jpg_ovl is not None and jpg_ovl[:3] == b"\xff\xd8\xff"
    img_raw = cv2.imdecode(np.frombuffer(jpg_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    img_ovl = cv2.imdecode(np.frombuffer(jpg_ovl, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_raw.mean() < 1.0 and img_ovl.sum() > img_raw.sum() + 10000


def test_calibration_3d_correspondences_and_sandbox_file():
    """Verify 3D pinhole BEV homography, 4-point correspondences, and sandbox_calibration.json."""
    import math
    from yolobase.calibration import (
        compute_bev_from_camera_3d,
        compute_bev_from_correspondences,
        load_calibrations_from_file,
    )

    pos = np.array([0.0, 11.0, 0.0], dtype=np.float64)
    look = np.array([50.0, 0.5, 0.0], dtype=np.float64)
    w, h = 1280, 720
    vfov = 60.0 * 0.62
    H_mat, vp_y = compute_bev_from_camera_3d(pos, look, w, h, hfov_deg=60.0, fov_scale=0.62, ground_y=2.0)
    assert H_mat.shape == (3, 3)
    assert 0.0 < vp_y < h * 0.5

    # Project 4 known 3D points on Y=2.0m into pixels, then recover (X, Z) via H_mat
    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fy = (h * 0.5) / math.tan(math.radians(vfov) * 0.5)

    ground_pts = [(30.0, -4.0), (30.0, 4.0), (80.0, -6.0), (80.0, 6.0)]
    img_pts = []
    for gx, gz in ground_pts:
        rel = np.array([gx, 2.0, gz]) - pos
        xc, yc, zc = float(rel @ right), float(rel @ up), float(rel @ fwd)
        u_px = w * 0.5 + fy * (xc / zc)
        v_px = h * 0.5 - fy * (yc / zc)
        img_pts.append((u_px, v_px))
        p_hom = H_mat.astype(np.float64) @ np.array([u_px, v_px, 1.0])
        rx, rz = p_hom[0] / p_hom[2], p_hom[1] / p_hom[2]
        assert abs(rx - gx) < 1e-3 and abs(rz - gz) < 1e-3

    # 4-point correspondence homography should match the exact 3D camera homography
    H_corr = compute_bev_from_correspondences(img_pts, ground_pts)
    for (u_px, v_px), (gx, gz) in zip(img_pts, ground_pts):
        p_hom = H_corr.astype(np.float64) @ np.array([u_px, v_px, 1.0])
        assert abs(p_hom[0] / p_hom[2] - gx) < 1e-3
        assert abs(p_hom[1] / p_hom[2] - gz) < 1e-3

    # Sandbox calibration file shipped in configs/ must load all 30 cameras cleanly
    cals = load_calibrations_from_file(BASE_DIR / "configs" / "sandbox_calibration.json", w, h)
    assert len(cals) == 30
    assert cals["cam01"].bev_matrix is not None and cals["cam01"].ground_y == 0.0
    assert cals["cam06"].bev_matrix is not None and cals["cam06"].ground_y > 2.0


@pytest.mark.parametrize("use_native", [True, False])
def test_bev_kinematics_accuracy_outlier_rejection_static_and_headway(use_native):
    """Verify C++20 and Python-fallback BEV Huber-IRLS recover exact speed, reject glitches, zero stopped cars, and compute ground headway."""
    if use_native and not NATIVE_AVAILABLE:
        pytest.skip("Native extension not built")
    import math
    from yolobase.calibration import compute_bev_from_camera_3d

    w, h = 1280, 720
    pos = np.array([0.0, 11.0, -25.0], dtype=np.float64)
    look = np.array([45.0, 0.5, 0.0], dtype=np.float64)
    vfov = 37.2
    H_mat, vp_y = compute_bev_from_camera_3d(pos, look, w, h, vfov_deg=vfov, ground_y=0.0)

    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fy = (h * 0.5) / math.tan(math.radians(vfov) * 0.5)

    def proj_box(gx, gz, jitter_x=0.0, jitter_y=0.0):
        rel = np.array([gx, 0.0, gz]) - pos
        xc, yc, zc = float(rel @ right), float(rel @ up), float(rel @ fwd)
        u_px = w * 0.5 + fy * (xc / zc) + jitter_x
        v_bot = h * 0.5 - fy * (yc / zc) + jitter_y
        bw = 45.0 * (45.0 / max(zc, 5.0))
        bh = 32.0 * (45.0 / max(zc, 5.0))
        # Place bottom contact at anchor_y_ratio=0.98
        y2 = v_bot + 0.02 * bh
        y1 = y2 - bh
        return [u_px - 0.5 * bw, y1, u_px + 0.5 * bw, y2]

    engine, _ = create_stream_engine(
        use_native=use_native,
        max_streams=1,
        frame_w=w,
        frame_h=h,
        cold_start_kmh=0.0,
        anchor_y_ratio=0.98,
    )
    engine.set_bev_matrix(0, H_mat.reshape(-1))
    engine.set_vp_y(0, vp_y)

    # Car 1 & Car 2 moving at exact 60.0 km/h (16.6667 m/s) along +X, separated by 18.0 m headway;
    # Car 3 parked (0.0 km/h) with +-1.0 px detector jitter.
    rng = np.random.default_rng(7)
    fps = 15.0
    v_true_mps = 60.0 / 3.6
    ts = 10.0
    lead_speeds, follow_speeds, stop_speeds, headways = [], [], [], []

    for step in range(45):
        ts += 1.0 / fps
        dt_tot = step / fps
        x_follow = 10.0 + v_true_mps * dt_tot
        x_lead = x_follow + 18.0
        # Inject a single-frame 18 px outlier glitch on lead car at step 25!
        jx_lead = 18.0 if step == 25 else float(rng.normal(0.0, 0.5))
        jy_lead = -12.0 if step == 25 else float(rng.normal(0.0, 0.5))
        b_lead = proj_box(x_lead, 0.0, jx_lead, jy_lead)
        b_follow = proj_box(x_follow, 0.0, float(rng.normal(0.0, 0.5)), float(rng.normal(0.0, 0.5)))
        b_stop = proj_box(55.0, 8.0, float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)))

        dets = np.array([
            [*b_lead, 0.92, 2.0],
            [*b_follow, 0.91, 2.0],
            [*b_stop, 0.90, 2.0],
        ], dtype=np.float32)
        _, f32, i32, _ = engine.process_batch(
            np.array([0], dtype=np.int32),
            np.array([ts], dtype=np.float64),
            np.array([0, 3], dtype=np.int32),
            dets,
        )
        if step >= 20 and len(f32) == 3:
            # Identify tracks by x-center proximity to expected boxes
            centers = 0.5 * (f32[:, 0] + f32[:, 2])
            idx_lead = int(np.argmin(np.abs(centers - 0.5 * (b_lead[0] + b_lead[2]))))
            idx_follow = int(np.argmin(np.abs(centers - 0.5 * (b_follow[0] + b_follow[2]))))
            idx_stop = int(np.argmin(np.abs(centers - 0.5 * (b_stop[0] + b_stop[2]))))
            lead_speeds.append(float(f32[idx_lead, 5]))
            follow_speeds.append(float(f32[idx_follow, 5]))
            stop_speeds.append(float(f32[idx_stop, 5]))
            if int(i32[idx_follow, 3]) == int(i32[idx_lead, 0]):
                headways.append(float(f32[idx_follow, 8]))

    assert abs(np.median(follow_speeds) - 60.0) < 2.5, f"follow speed off: {np.median(follow_speeds)}"
    assert abs(np.median(lead_speeds) - 60.0) < 3.0, f"lead speed off (outlier?): {np.median(lead_speeds)}"
    assert max(lead_speeds) < 75.0, f"Single-frame outlier caused velocity spike: max={max(lead_speeds)}"
    assert np.mean(stop_speeds) < 0.5, f"Stopped vehicle failed static gate: mean={np.mean(stop_speeds)}"
    assert headways and abs(np.median(headways) - 18.0) < 2.0, f"BEV ground headway off: {headways}"


@pytest.mark.parametrize("use_native", [True, False])
def test_frame_hub_pack_batch_selected_zero_copy_stride(use_native):
    """Verify pack_batch_selected copies ONLY masked detect slots and honors max_copy cap."""
    if use_native and not NATIVE_AVAILABLE:
        pytest.skip("Native extension not built")
    hub, _ = create_frame_hub(6, 16, 24, 3, use_native=use_native)
    for slot in range(6):
        hub.push_frame(slot, np.full((16, 24, 3), 20 + slot, dtype=np.uint8), 100 + slot, 1.0 + slot * 0.01)

    # Mask: even slots detect (0, 2, 4), odd slots predict-only (1, 3, 5); cap detect dst at 2 frames!
    mask = np.array([1, 0, 1, 0, 1, 0], dtype=np.uint8)
    dst = np.zeros((2, 16, 24, 3), dtype=np.uint8)
    cnt, copied, slots, fids, ts, cflags = hub.pack_batch_selected(dst, 6, mask, True)
    assert copied == 2
    assert cnt == 5  # slots 0, 1, 2, 3, 5 packed; slot 4 deferred because max_copy=2 was reached!
    assert 4 not in slots.tolist()
    assert int(dst[0, 0, 0, 0]) == 20 and int(dst[1, 0, 0, 0]) == 22
    assert int(cflags.sum()) == 2
    assert hub.ready_count() == 1  # slot 4 remains ready for next cycle

    # Next cycle picks up slot 4 cleanly
    cnt2, copied2, slots2, _, _, cflags2 = hub.pack_batch_selected(dst, 6, mask, True)
    assert (cnt2, copied2, slots2.tolist(), cflags2.tolist()) == (1, 1, [4], [1])
    assert int(dst[0, 0, 0, 0]) == 24


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused letterbox")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fused_letterbox_fp16_and_fp32_match_pytorch(dtype):
    """Verify single-pass CuPy letterbox (FP32 & FP16) matches PyTorch reference with zero VRAM churn."""
    pytest.importorskip("cupy")
    from yolobase.inference.base import gpu_preprocess_batch
    from yolobase.inference.fused_letterbox import make_fused_preprocessor

    rng = np.random.default_rng(123)
    host = torch.from_numpy(rng.integers(0, 256, (4, 360, 640, 3), dtype=np.uint8)).pin_memory()
    dst = torch.empty((4, 3, 384, 640), dtype=dtype, device="cuda:0")
    fused = make_fused_preprocessor(dst)

    half = dtype == torch.float16
    ref, s_ref, pl_ref, pt_ref, _, _ = gpu_preprocess_batch(
        host, 3, device=torch.device("cuda:0"), half=half, imgsz=640, stride=32, roi=[0.0, 0.0, 1.0, 1.0]
    )
    out, s_out, pl_out, pt_out, _, _ = fused(
        host, 3, device=torch.device("cuda:0"), half=half, imgsz=640, stride=32, roi=[0.0, 0.0, 1.0, 1.0]
    )
    torch.cuda.synchronize()
    assert (s_out, pl_out, pt_out) == (s_ref, pl_ref, pt_ref)
    assert out.dtype == dtype and out.shape == ref.shape
    max_diff = float((out.float() - ref.float()).abs().max().item())
    assert max_diff < (2e-3 if half else 1e-5), f"Fused letterbox ({dtype}) max_diff={max_diff}"


@pytest.mark.parametrize("use_native", [True, False])
def test_frame_hub_motion_scores_native_and_python(use_native):
    """Verify Reducto sparse-grid motion score detects static vs moving scenes identically in C++ and Python."""
    if use_native and not NATIVE_AVAILABLE:
        pytest.skip("Native extension not built")
    hub, _ = create_frame_hub(3, 180, 320, 3, use_native=use_native)
    f_bg = np.full((180, 320, 3), 80, dtype=np.uint8)
    f_move = f_bg.copy()
    f_move[40:140, 80:240] = 220

    # Slot 0: first frame -> high motion score (>= 200)
    hub.push_frame(0, f_bg, 1, 1.0)
    scores0 = hub.get_motion_scores()
    assert float(scores0[0]) >= 200.0

    # Slot 0: identical second frame -> zero motion (idle camera!)
    hub.push_frame(0, f_bg, 2, 1.03)
    scores1 = hub.get_motion_scores()
    assert float(scores1[0]) < 0.01

    # Slot 0: moving object enters -> strong positive motion score (> 10)
    hub.push_frame(0, f_move, 3, 1.06)
    scores2 = hub.get_motion_scores()
    assert float(scores2[0]) > 10.0


def test_project_fitted_3d_cuboid_and_3d_overlay_render():
    """Verify 3D perspective cuboid fitting hugs the 2D bbox tightly and renders 3D/corners/rect overlays."""
    from yolobase.calibration import load_calibrations_from_file, project_fitted_3d_cuboid

    cals = load_calibrations_from_file(BASE_DIR / "configs" / "sandbox_calibration.json", 640, 360)
    cal = cals["cam23"]
    assert cal.cam_pos is not None and cal.fx > 0.0

    # Project a realistic ground vehicle position from cam23's BEV homography
    H = cal.bev_matrix
    bbox = [240.0, 210.0, 330.0, 265.0]
    u_a, v_a = 0.5 * (bbox[0] + bbox[2]), bbox[1] + 0.98 * (bbox[3] - bbox[1])
    g = H.astype(np.float64) @ np.array([u_a, v_a, 1.0])
    gx, gz = float(g[0] / g[2]), float(g[1] / g[2])

    cuboid = project_fitted_3d_cuboid(cal, bbox, gx, gz, 1.0, 0.25, "Car")
    assert cuboid is not None and len(cuboid) == 8
    arr = np.asarray(cuboid, dtype=np.float64)
    # Fitted cuboid envelope must hug the exact 2D bbox within 0.2 px!
    assert abs(float(arr[:, 0].min()) - bbox[0]) < 0.2
    assert abs(float(arr[:, 0].max()) - bbox[2]) < 0.2
    assert abs(float(arr[:, 1].min()) - bbox[1]) < 0.2
    assert abs(float(arr[:, 1].max()) - bbox[3]) < 0.2

    # Pedestrians intentionally skip 3D car cuboids and use sleek HUD corner brackets
    assert project_fitted_3d_cuboid(cal, bbox, gx, gz, 1.0, 0.25, "Person") is None

    # Edge-clipped vehicles touching frame border must gracefully fall back to HUD corners (no warped 3D box!)
    edge_bbox = [575.0, 290.0, 639.0, 359.0]
    assert project_fitted_3d_cuboid(cal, edge_bbox, gx, gz, 1.0, 0.25, "Truck") is None

    # Render all 3 overlay styles non-destructively
    snap = {
        "frame_width": 640,
        "frame_height": 360,
        "boxes": [
            {
                "track_id": 7,
                "class_id": 1,
                "class_name": "Car",
                "confidence": 0.91,
                "bbox": bbox,
                "speed": 48.2,
                "cuboid_2d": cuboid,
            },
            {
                "track_id": 9,
                "class_id": 0,
                "class_name": "Person",
                "confidence": 0.85,
                "bbox": [100.0, 180.0, 125.0, 240.0],
                "speed": 4.0,
            },
        ],
    }
    raw = np.zeros((360, 640, 3), dtype=np.uint8)
    for style in ("3d", "corners", "rect"):
        vis = YoloPipeline.draw_boxes_overlay(raw, snap, style=style)
        assert raw.sum() == 0
        assert vis.shape == raw.shape and vis.sum() > 20000


def test_hybrid_cv_verifier_and_low_freq_transformer_auditor():
    """Verify selective BG non-fading, horizon FP filter, BEV soft-rescue, blob-rescue, and slow-tier auditor."""
    from yolobase.calibration import load_calibrations_from_file
    from yolobase.hybrid_cv import HybridMotionVerifier, LowFreqTransformerAuditor

    cals = load_calibrations_from_file(BASE_DIR / "configs" / "sandbox_calibration.json", 640, 360)
    cal = cals["cam23"]
    verifier = HybridMotionVerifier(
        num_streams=2,
        frame_w=640,
        frame_h=360,
        conf_threshold=0.28,
        soft_conf_threshold=0.12,
        enable_blob_rescue=True,
    )

    bg_frame = np.full((360, 640, 3), 110, dtype=np.uint8)
    empty = np.empty((0, 6), dtype=np.float32)
    # Warm up background model on 5 empty frames
    for _ in range(5):
        verifier.verify_and_rescue(0, bg_frame, empty, cal=cal)

    # Frame with a structured vehicle at road level (below horizon, ~2.0m physical width on cam23)
    veh_frame = bg_frame.copy()
    cv2.rectangle(veh_frame, (260, 220), (324, 260), (220, 220, 225), -1)
    cv2.rectangle(veh_frame, (268, 226), (316, 240), (35, 35, 45), -1)  # dark windshield edge structure
    cv2.rectangle(veh_frame, (264, 250), (278, 260), (20, 20, 20), -1)  # front tire

    # 1. Sky false positive above horizon must be filtered; weak road car (conf=0.16) must be rescued!
    dets_in = np.array(
        [
            [200.0, 5.0, 240.0, 35.0, 0.85, 1.0],      # above vp_y -> impossible sky FP
            [260.0, 220.0, 324.0, 260.0, 0.16, 1.0],   # weak YOLO candidate on real foreground car -> soft rescue!
        ],
        dtype=np.float32,
    )
    out = verifier.verify_and_rescue(0, veh_frame, dets_in, cal=cal)
    assert verifier.stats.horizon_filtered == 1
    assert verifier.stats.soft_rescued == 1
    assert len(out) == 1 and float(out[0, 4]) >= 0.28

    # 2. Pure traditional foreground blob rescue (0 YOLO dets for 2 consecutive frames -> rescued!)
    verifier.verify_and_rescue(0, veh_frame, empty, cal=cal)  # 1st frame registers blob + audit hint
    assert verifier.pop_priority_audit_slot() == 0
    out_blob = verifier.verify_and_rescue(0, veh_frame, empty, cal=cal)  # 2nd persistent frame rescues blob!
    assert verifier.stats.blob_rescued >= 1
    assert len(out_blob) == 1

    # 3. Low-frequency Transformer auditor asynchronously injects entering vehicle into fast loop
    injected = np.array([[120.0, 225.0, 190.0, 270.0, 0.78, 1.0]], dtype=np.float32)
    auditor = LowFreqTransformerAuditor(
        num_streams=1,
        interval_s=0.05,
        detector_fn=lambda _fr: injected,
    )
    auditor.start(lambda _slot: veh_frame, lambda: 0)
    time.sleep(0.15)
    auditor.stop()
    assert auditor.audits_completed >= 1
    extra = auditor.consume_slot_dets(0)
    assert extra is not None and len(extra) == 1
    merged = verifier.verify_and_rescue(0, bg_frame, empty, cal=cal, extra_audit_dets=extra)
    assert len(merged) == 1 and verifier.stats.transformer_rescued == 1


@pytest.mark.parametrize("use_native", [True, False])
def test_track_class_voting_prevents_flicker_and_allows_true_correction(use_native):
    """Verify confidence-squared EMA class voting eliminates single/multi-frame flicker in C++ & Python."""
    if use_native and not NATIVE_AVAILABLE:
        pytest.skip("Native extension not built")
    engine, _ = create_stream_engine(use_native=use_native, max_streams=1, frame_w=640, frame_h=360)

    def step(ts, x1, score, cls_id):
        dets = np.array([[x1, 150.0, x1 + 70.0, 210.0, score, float(cls_id)]], dtype=np.float32)
        _, _, i32, _ = engine.process_batch(
            np.array([0], dtype=np.int32),
            np.array([ts], dtype=np.float64),
            np.array([0, 1], dtype=np.int32),
            dets,
        )
        return int(i32[0, 1]) if len(i32) else -1

    # Scenario A: Established Car (cls=1, conf=0.88 x 6 frames) followed by 3 noisy Truck frames (0.30/0.55)
    # must stay locked on Car (cls=1) with zero flicker!
    ts = 10.0
    x = 100.0
    for _ in range(6):
        ts += 1.0 / 15.0
        x += 3.0
        assert step(ts, x, 0.88, 1) == 1

    for noisy_conf in (0.30, 0.55, 0.52):
        ts += 1.0 / 15.0
        x += 3.0
        assert step(ts, x, noisy_conf, 3) == 1, "Noisy minority detections must not cause class flickering"

    # Scenario B: Genuine early misread (1 weak Car @ 0.52) followed by strong consistent Truck (0.92 x 6)
    # should smoothly correct ONCE to Truck (cls=3) and stay locked!
    engine.reset_stream(0)
    ts = 20.0
    x = 120.0
    assert step(ts, x, 0.52, 1) == 1
    out_cls = []
    for _ in range(6):
        ts += 1.0 / 15.0
        x += 3.0
        out_cls.append(step(ts, x, 0.92, 3))
    assert out_cls[-1] == 3, f"Expected genuine close-up Truck correction, got {out_cls}"
    # Verify monotone switch (at most 1 class transition, never ping-ponging back to Car!)
    transitions = sum(1 for a, b in zip(out_cls, out_cls[1:]) if a != b)
    assert transitions <= 1


def test_hybrid_cv_cross_class_dedup_and_3d_size_car_truck_guard():
    """Verify end2end cross-class dedup and 3D physical-size prior stop Cars from being labeled Truck."""
    from yolobase.calibration import load_calibrations_from_file
    from yolobase.hybrid_cv import HybridMotionVerifier, estimate_3d_box_dimensions

    cals = load_calibrations_from_file(BASE_DIR / "configs" / "sandbox_calibration.json", 640, 360)
    cal = cals["cam06"]  # Bridge camera where oncoming black sedans can look boxy in 2D
    verifier = HybridMotionVerifier(
        num_streams=1,
        frame_w=640,
        frame_h=360,
        conf_threshold=0.28,
        soft_conf_threshold=0.14,
        enable_blob_rescue=False,
        enable_3d_size_prior=True,
    )

    # Project exact 1.6m tall Sedan vs 3.5m tall Box Truck at depth ~35m on cam06 bridge
    H = cal.bev_matrix
    cx, vy = 300.0, 240.0
    g = H.astype(np.float64) @ np.array([cx, vy, 1.0])
    gx, gz = float(g[0] / g[2]), float(g[1] / g[2])
    rel = np.array([gx, cal.ground_y, gz]) - cal.cam_pos
    zc = float(rel @ cal.cam_fwd)
    px_per_m_x = cal.fx / zc
    rel_top = np.array([gx, cal.ground_y + 1.0, gz]) - cal.cam_pos
    v0 = 180.0 - cal.fy * (float(rel @ cal.cam_up) / zc)
    v1 = 180.0 - cal.fy * (float(rel_top @ cal.cam_up) / float(rel_top @ cal.cam_fwd))
    px_per_m_y = abs(v0 - v1)

    sedan_box = [cx - 1.0 * px_per_m_x, vy - 1.6 * px_per_m_y, cx + 1.0 * px_per_m_x, vy]
    truck_box = [cx + 60.0 - 1.3 * px_per_m_x, vy - 3.5 * px_per_m_y, cx + 60.0 + 1.3 * px_per_m_x, vy]
    edge_truck = [5.0, 290.0, 65.0, 359.0]  # edge-clipped entering vehicle -> must NOT be downgraded

    pw_s, ph_s, _ = estimate_3d_box_dimensions(cal, *sedan_box)
    pw_t, ph_t, _ = estimate_3d_box_dimensions(cal, *truck_box)
    assert ph_s is not None and ph_s < 2.2
    assert ph_t is not None and ph_t > 3.2

    dets = np.array(
        [
            [*sedan_box, 0.72, 3.0],      # Sedan falsely predicted as Truck -> must become Car (1)!
            [*sedan_box, 0.38, 1.0],      # Cross-class duplicate on same sedan -> must be deduped!
            [*truck_box, 0.80, 3.0],      # Real 3.5m tall Truck -> must stay Truck (3)!
            [*edge_truck, 0.65, 3.0],     # Edge-clipped Truck -> must stay Truck (3)!
        ],
        dtype=np.float32,
    )
    out = verifier.verify_and_rescue(0, None, dets, cal=cal)
    assert len(out) == 3, f"Expected 3 deduplicated detections, got {len(out)}"
    assert verifier.stats.size_reclassified == 1
    assert verifier.stats.cross_class_deduped == 1

    # Match outputs by x-center to check final class IDs
    out_sorted = sorted(out.tolist(), key=lambda r: r[0])
    assert int(out_sorted[0][5]) == 3  # edge_truck stays Truck
    assert int(out_sorted[1][5]) == 1  # sedan_box corrected Truck -> Car!
    assert int(out_sorted[2][5]) == 3  # real 3.5m truck_box stays Truck!


def test_python_fallback_predict_only_preserves_and_expires_tracks():
    """Verify PyStreamEngine keeps and advances active tracks on skipped frames (no flicker)."""
    engine, is_native = create_stream_engine(use_native=False, max_streams=1, frame_w=640, frame_h=360)
    assert not is_native

    ts = 10.0
    x, y = 100.0, 140.0
    tid_ref = None
    for step in range(8):
        ts += 1.0 / 15.0
        x += 6.0
        y += 2.0
        slots = np.array([0], dtype=np.int32)
        timestamps = np.array([ts], dtype=np.float64)
        if step >= 2 and (step % 2 == 1):
            offsets = np.array([0, 0], dtype=np.int32)
            dets = np.empty((0, 6), dtype=np.float32)
            flags = np.array([1], dtype=np.uint8)
        else:
            offsets = np.array([0, 1], dtype=np.int32)
            dets = np.array([[x, y, x + 50.0, y + 30.0, 0.88, 1.0]], dtype=np.float32)
            flags = np.array([0], dtype=np.uint8)

        _, items_f32, items_i32, summaries = engine.process_batch_with_flags(slots, timestamps, offsets, dets, flags)
        assert len(items_i32) == 1, f"Track vanished on step {step}"
        assert int(summaries[0, 0]) == 1
        if tid_ref is None:
            tid_ref = int(items_i32[0, 0])
        else:
            assert int(items_i32[0, 0]) == tid_ref
            assert abs(float(items_f32[0, 0]) - x) < 15.0

    # After gap exceeds 1.0s without a real detection, predict_only stops emitting stale tracks.
    _, _, items_i32, _ = engine.process_batch_with_flags(
        np.array([0], dtype=np.int32),
        np.array([ts + 1.5], dtype=np.float64),
        np.array([0, 0], dtype=np.int32),
        np.empty((0, 6), dtype=np.float32),
        np.array([1], dtype=np.uint8),
    )
    assert len(items_i32) == 0


def test_resolve_hybrid_class_ids_matches_taxonomy():
    from yolobase.config import HybridCVConfig
    from yolobase.pipeline import _resolve_hybrid_class_ids

    hcfg = HybridCVConfig(enabled=True, enable_3d_size_prior=True, car_class_id=1, bus_class_id=2, truck_class_id=3)
    road5 = {0: "Person", 1: "Car", 2: "Bus", 3: "Truck", 4: "TwoWheeler"}
    assert _resolve_hybrid_class_ids(road5, hcfg) == (True, 1, 2, 3)

    coco = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    assert _resolve_hybrid_class_ids(coco, hcfg) == (True, 2, 5, 7)

    unrelated = {0: "cat", 1: "dog"}
    assert _resolve_hybrid_class_ids(unrelated, hcfg)[0] is False


def _login_admin(client) -> None:
    resp = client.post("/api/v1/auth/login", json={"account": "admin", "password": "123456"})
    assert resp.status_code == 200, resp.text


def test_ws_telemetry_omits_null_risks_and_boxes(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from yolobase.api import server as api_server
    from yolobase.config import AppConfig
    from yolobase.pipeline import PipelineMetrics

    class _FakeTraffic:
        def get_stream_boxes(self, cid):
            return {"stream_id": cid, "frame_id": 1, "boxes": []} if cid == "cam01" else None

    class _FakeRisk:
        def get_stream_risk(self, cid):
            return {"stream_id": cid, "risk_score": 0.1, "risk_level": "normal", "stale": False} if cid == "cam01" else None

    class _FakePipeline:
        def __init__(self, _cfg):
            self.stream_ids = ["cam01", "cam02"]
            self.traffic_plugin = _FakeTraffic()
            self.risk_plugin = _FakeRisk()

        def start(self):
            pass

        def stop(self):
            pass

        def get_metrics(self):
            return PipelineMetrics(running=True, backend="pytorch_fast", num_streams=2)

        def get_streams_summary(self):
            return []

        def get_fps_history(self):
            return []

    monkeypatch.setattr(api_server, "YoloPipeline", _FakePipeline)
    cfg = AppConfig()
    cfg.database.path = str(tmp_path / "test.db")
    app = api_server.create_app(cfg)
    with TestClient(app) as client:
        _login_admin(client)
        with client.websocket_connect("/ws/telemetry") as ws:
            payload = ws.receive_json()
    assert payload["boxes"] == {"cam01": {"stream_id": "cam01", "frame_id": 1, "boxes": []}}
    assert payload["risks"] == {"cam01": {"stream_id": "cam01", "risk_score": 0.1, "risk_level": "normal", "stale": False}}


def test_road_network_endpoint_serves_static_copy_without_stream_urls(monkeypatch, tmp_path):
    """GET /api/v1/road-network serves pre-saved static GIS data and strips upstream rtsp/webrtc URLs."""
    from fastapi.testclient import TestClient
    from yolobase.api import server as api_server
    from yolobase.config import AppConfig, load_config
    from yolobase.pipeline import PipelineMetrics

    class _NoopPipeline:
        def __init__(self, _cfg):
            self.stream_ids = []
            self.traffic_plugin = None
            self.risk_plugin = None

        def start(self):
            pass

        def stop(self):
            pass

        def get_metrics(self):
            return PipelineMetrics(running=True)

        def get_streams_summary(self):
            return []

        def get_fps_history(self):
            return []

    monkeypatch.setattr(api_server, "YoloPipeline", _NoopPipeline)

    # Configured sandbox static GIS file
    cfg = load_config(BASE_DIR / "config.sandbox.yaml")
    cfg.database.path = str(tmp_path / "sandbox.db")
    with TestClient(api_server.create_app(cfg)) as client:
        _login_admin(client)
        resp = client.get("/api/v1/road-network")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["cameras"]) == 30
        assert len(body["roads"]) >= 30
        for cam in body["cameras"]:
            assert "rtsp_url" not in cam
            assert "webrtc_url" not in cam

    # Unconfigured -> 404
    empty_cfg = AppConfig()
    empty_cfg.database.path = str(tmp_path / "empty.db")
    with TestClient(api_server.create_app(empty_cfg)) as client:
        _login_admin(client)
        assert client.get("/api/v1/road-network").status_code == 404


def test_vehicles_endpoint_returns_bev_projected_tracks_and_flags_conflicts(monkeypatch, tmp_path):
    """GET /api/v1/vehicles converts pure-vision world (x, z) to (x, y_bp) and marks risk conflicts."""
    import time
    from fastapi.testclient import TestClient
    from yolobase.api import server as api_server
    from yolobase.config import AppConfig
    from yolobase.pipeline import PipelineMetrics
    from yolobase.plugins.base import StreamFrameResult, TrackedObject
    from yolobase.plugins.traffic import TrafficAnalyticsPlugin

    plugin = TrafficAnalyticsPlugin()
    plugin.on_start(["cam01"])
    now = time.time()
    plugin.on_batch_results(
        [
            StreamFrameResult(
                slot_idx=0,
                stream_id="cam01",
                frame_id=1,
                timestamp_s=now,
                timestamp_ms=int(now * 1000),
                frame_width=640,
                frame_height=360,
                objects=[
                    TrackedObject(track_id=11, class_id=2, class_name="car", bbox=[10, 10, 50, 50], confidence=0.9, speed_kmh=42.5, world_x=100.0, world_z=-215.0),
                    TrackedObject(track_id=12, class_id=0, class_name="person", bbox=[10, 10, 20, 40], confidence=0.8, speed_kmh=3.0, world_x=102.0, world_z=-210.0),
                    TrackedObject(track_id=13, class_id=7, class_name="truck", bbox=[60, 10, 120, 80], confidence=0.85, speed_kmh=30.0, world_x=None, world_z=None),
                ],
                vehicle_count=3,
                entry_count=0,
                exit_count=0,
                flow_per_min=10.0,
                avg_speed_kmh=36.0,
                max_speed_kmh=42.5,
            )
        ]
    )

    class _FakeRisk:
        def get_snapshot(self):
            return {"streams": {"cam01": {"stale": False, "conflicts": [{"follower_id": 11, "leader_id": 99}]}}}

    class _FakePipeline:
        def __init__(self, _cfg):
            self.stream_ids = ["cam01"]
            self.traffic_plugin = plugin
            self.risk_plugin = _FakeRisk()

        def start(self):
            pass

        def stop(self):
            pass

        def get_metrics(self):
            return PipelineMetrics(running=True)

        def get_streams_summary(self):
            return []

        def get_fps_history(self):
            return []

    monkeypatch.setattr(api_server, "YoloPipeline", _FakePipeline)
    cfg = AppConfig()
    cfg.database.path = str(tmp_path / "vehicles.db")
    with TestClient(api_server.create_app(cfg)) as client:
        _login_admin(client)
        resp = client.get("/api/v1/vehicles")
        assert resp.status_code == 200
        vehicles = resp.json()["vehicles"]
    assert vehicles == [
        {"id": 11, "stream_id": "cam01", "type": "car", "x": 100.0, "y_bp": 215.0, "speed_kmh": 42.5, "anomaly": True}
    ]


def test_frame_jpeg_exposes_frame_metadata_headers_and_caches_meta(monkeypatch, tmp_path):
    """GET /api/v1/streams/{id}/frame.jpg exposes X-Frame-Id and X-Frame-Timestamp-Ms; cache preserves them."""
    from fastapi.testclient import TestClient
    from yolobase.api import server as api_server
    from yolobase.config import AppConfig
    from yolobase.native import PyFrameHub
    from yolobase.pipeline import PipelineMetrics, YoloPipeline

    # 1. Pipeline preview cache retains the cached frame's metadata when throttling re-encode
    cfg = AppConfig()
    cfg.database.path = str(tmp_path / "frames.db")
    cfg.preview.max_fps = 1
    pipe = YoloPipeline(cfg)
    hub = PyFrameHub(1, 32, 48, 3)
    pipe._hub = hub
    pipe._stream_id_to_slot = {"cam01": 0}
    hub.push_frame(0, np.zeros((32, 48, 3), dtype=np.uint8), 10, 12.345)
    first = pipe.get_preview_jpeg_with_meta("cam01")
    assert first is not None and first[1] == 10 and abs(first[2] - 12345.0) < 1e-3
    hub.push_frame(0, np.full((32, 48, 3), 120, dtype=np.uint8), 11, 12.412)
    throttled = pipe.get_preview_jpeg_with_meta("cam01")
    assert throttled is not None and throttled[0] == first[0]
    assert throttled[1] == 10 and abs(throttled[2] - 12345.0) < 1e-3

    # 2. HTTP endpoint exposes headers and returns 404 when missing
    class _FakePipeline:
        def __init__(self, _cfg):
            self.stream_ids = ["cam01"]
            self.traffic_plugin = None
            self.risk_plugin = None

        def start(self):
            pass

        def stop(self):
            pass

        def get_metrics(self):
            return PipelineMetrics(running=True)

        def get_streams_summary(self):
            return []

        def get_fps_history(self):
            return []

        def get_preview_jpeg_with_meta(self, stream_id, *, overlay=False, style="3d"):
            if stream_id == "cam01":
                return b"\xff\xd8\xff\xd9", 42, 98765.432
            return None

    monkeypatch.setattr(api_server, "YoloPipeline", _FakePipeline)
    with TestClient(api_server.create_app(cfg)) as client:
        _login_admin(client)
        r = client.get("/api/v1/streams/cam01/frame.jpg?overlay=true", headers={"Origin": "http://localhost:5174"})
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-store"
        assert r.headers["x-frame-id"] == "42"
        assert r.headers["x-frame-timestamp-ms"] == "98765.432"
        exposed = {h.strip().lower() for h in r.headers.get("access-control-expose-headers", "").split(",")}
        assert {"x-frame-id", "x-frame-timestamp-ms"} <= exposed
        assert client.get("/api/v1/streams/missing/frame.jpg").status_code == 404












