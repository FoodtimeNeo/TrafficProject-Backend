"""Semi-automated road frame sampler & pre-labeler (YOLO + X-AnyLabeling JSON export).

Workflow:
  1. Extract motion-diverse frames from raw road videos / RTSP recordings (skipping duplicate static frames)
  2. Run a large high-res teacher model (e.g. yolo11m/yolo11l/yolo11x @ imgsz=960) to pre-label vehicles
  3. Export BOTH standard YOLO `.txt` labels AND X-AnyLabeling `.json` files so you can open the folder
     directly in X-AnyLabeling (CVHub520/X-AnyLabeling) for 5-10x faster human review & correction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Default COCO -> 6-class road monitoring schema
COCO_TO_ROAD = {
    2: (0, "car"),
    7: (1, "truck"),
    5: (2, "bus"),
    3: (3, "motorcycle"),
    1: (4, "bicycle"),
    0: (5, "person"),
}


def sample_diverse_frames(
    video_path: Path,
    out_img_dir: Path,
    *,
    every_n_frames: int = 15,
    min_diff: float = 4.0,
    max_frames: int = 500,
) -> list[Path]:
    """Extract frames with frame-difference filtering to avoid near-duplicate static frames."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    saved: list[Path] = []
    prev_small: np.ndarray | None = None
    idx = 0
    stem = video_path.stem

    while len(saved) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % every_n_frames != 0:
            continue
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
        if prev_small is not None:
            diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            if diff < min_diff:
                continue
        prev_small = small
        out_path = out_img_dir / f"{stem}_{idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved.append(out_path)

    cap.release()
    return saved


def prelabel_directory(
    images_dir: Path,
    labels_dir: Path,
    *,
    teacher_model: str = "models/yolo11m.pt",
    imgsz: int = 960,
    conf: float = 0.25,
    export_xanylabeling: bool = True,
) -> int:
    """Run high-res teacher inference to generate YOLO .txt + X-AnyLabeling .json pre-labels."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(teacher_model)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    if not img_paths:
        print(f"No images found in {images_dir}")
        return 0

    total_boxes = 0
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = model(img, imgsz=imgsz, conf=conf, verbose=False)[0]

        yolo_lines: list[str] = []
        shapes: list[dict] = []

        if res.boxes is not None and len(res.boxes) > 0:
            data = res.boxes.data.cpu().numpy()
            for x1, y1, x2, y2, score, raw_cls in data:
                mapped = COCO_TO_ROAD.get(int(raw_cls))
                if mapped is None:
                    continue
                cls_id, cls_name = mapped
                xc = ((x1 + x2) * 0.5) / w
                yc = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                shapes.append({
                    "label": cls_name,
                    "score": round(float(score), 4),
                    "points": [[float(x1), float(y1)], [float(x2), float(y2)]],
                    "group_id": None,
                    "shape_type": "rectangle",
                    "flags": {},
                })
                total_boxes += 1

        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        if export_xanylabeling:
            json_obj = {
                "version": "2.4.0",
                "flags": {},
                "shapes": shapes,
                "imagePath": img_path.name,
                "imageData": None,
                "imageHeight": h,
                "imageWidth": w,
            }
            (images_dir / f"{img_path.stem}.json").write_text(
                json.dumps(json_obj, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    print(f"Pre-labeled {len(img_paths)} images ({total_boxes} boxes) -> {labels_dir}")
    if export_xanylabeling:
        print(f"X-AnyLabeling JSON files written alongside images in {images_dir}")
    return total_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample road video frames and pre-label with a strong teacher model")
    parser.add_argument("--video", type=str, default="", help="Optional video file to sample frames from")
    parser.add_argument("--images", type=str, required=True, help="Directory of images to pre-label")
    parser.add_argument("--labels", type=str, required=True, help="Output directory for YOLO .txt labels")
    parser.add_argument("--teacher", type=str, default="models/yolo11m.pt", help="Teacher .pt weight path")
    parser.add_argument("--imgsz", type=int, default=960, help="High-res teacher inference size (960 or 1280)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--every-n", type=int, default=15)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--no-xanylabeling", action="store_true")
    args = parser.parse_args()

    img_dir = Path(args.images)
    if args.video:
        saved = sample_diverse_frames(
            Path(args.video), img_dir, every_n_frames=args.every_n, max_frames=args.max_frames
        )
        print(f"Sampled {len(saved)} diverse frames from {args.video}")

    prelabel_directory(
        img_dir,
        Path(args.labels),
        teacher_model=args.teacher,
        imgsz=args.imgsz,
        conf=args.conf,
        export_xanylabeling=not args.no_xanylabeling,
    )


if __name__ == "__main__":
    main()
