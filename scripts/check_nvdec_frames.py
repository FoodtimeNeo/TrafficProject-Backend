"""Check the actual GPU ingest images against OpenCV using a target-site H.264 clip."""

import argparse
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolobase.config import load_config
from yolobase.ingest.cuda_frames import CudaFrameHub
from yolobase.ingest.nvdec_source import decoded_nv12


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--clip", required=True, type=Path)
    cli.add_argument("--frames", type=int, default=60)
    cli.add_argument("--every", type=int, default=5, help="Compare every Nth displayed frame")
    args = cli.parse_args()
    if not args.config.is_file() or not args.clip.is_file() or min(args.frames, args.every) < 1:
        cli.error("An existing config, local clip and positive frame counts are required")
    import av
    import PyNvVideoCodec as nv

    cfg = load_config(args.config).ingest
    height, width = cfg.height, cfg.width
    hub = CudaFrameHub(1, height, width)
    batch = torch.empty((1, height, width, 3), dtype=torch.uint8, device="cuda:0")
    cap = cv2.VideoCapture(str(args.clip), cv2.CAP_FFMPEG)
    stream = torch.cuda.current_stream(batch.device)
    compared = max_error = different = absolute_error = 0
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the clip")
        with av.open(str(args.clip)) as hw, av.open(str(args.clip)) as sw:
            reference = sw.decode(video=0)
            for index, (surface, pts) in enumerate(decoded_nv12(hw, nv, stream, threading.Event())):
                ref = next(reference, None)
                ok, bgr = cap.read()
                if not ok or ref is None or ref.pts is None or pts != ref.pts:
                    raise RuntimeError(f"Display timestamp alignment failed at frame {index}")
                if index % args.every:
                    continue
                # cv2 exposes frame indices on more builds than it exposes a reliable PTS.
                # Check image identity with the timestamped CPU decode before pairing.
                if not np.array_equal(ref.to_ndarray(format="bgr24"), bgr):
                    raise RuntimeError(f"Cannot establish identical CPU reference at frame {index}")
                expected = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                hub.push_frame(0, surface.clone(memory_format=torch.contiguous_format), index, 0)
                hub.pack_batch(batch, 1)
                difference = np.abs(batch[0].cpu().numpy().astype(np.int16) - expected)
                different += int(np.count_nonzero(difference))
                absolute_error += int(difference.sum())
                max_error = max(max_error, int(difference.max()))
                compared += 1
                if compared >= args.frames:
                    break
    finally:
        cap.release()
    values = compared * height * width * 3
    print(json.dumps(dict(frames=compared, requested=args.frames, every=args.every, ingest_size=[width, height],
                          different_values=different, max_abs_error=max_error,
                          mean_abs_error=absolute_error/values if values else None)))
    return 0 if compared == args.frames and different == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
