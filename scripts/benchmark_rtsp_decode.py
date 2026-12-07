"""Measure RTSP/TCP to a resized GPU tensor using PyAV or NVIDIA NVDEC (H.264)."""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import psutil
import pynvml
import torch
from torch.nn.functional import interpolate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolobase.config import load_config


def read_stream(url, nvcodec, stop, counts, slot):
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream), av.open(
        url, options={"rtsp_transport": "tcp"}, timeout=(8.0, 5.0)
    ) as container:
        video = container.streams.video[0]
        video.codec_context.thread_count = 1
        if video.codec_context.name != "h264":
            raise ValueError("This comparison requires H.264 input")
        if nvcodec:
            decoder = nvcodec.CreateDecoder(codec=nvcodec.cudaVideoCodec.H264, cudastream=stream.cuda_stream,
                                            usedevicememory=True, outputColorType=nvcodec.OutputColorType.RGBP)
            # RTSP can deliver SPS/PPS in SDP separately from the Annex B video packets.
            headers = video.codec_context.extradata or b""
            if headers and not headers.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
                raise ValueError("Expected Annex B H.264 parameters from RTSP")
        waiting_for_keyframe = True
        for packet in container.demux(video):
            if stop.is_set():
                return
            if not packet.size or (waiting_for_keyframe and not packet.is_keyframe):
                continue
            waiting_for_keyframe = False
            if nvcodec:
                if packet.is_keyframe and headers:
                    packet_data = av.Packet(headers + bytes(packet))
                else:
                    packet_data = packet
                encoded = nvcodec.PacketData()
                encoded.bsl, encoded.bsl_data = packet_data.size, packet_data.buffer_ptr
                encoded.pts = packet.pts or 0
                frames = decoder.Decode(encoded)
            else:
                frames = packet.decode()
            for frame in frames:
                if nvcodec:
                    rgb = torch.from_dlpack(frame)
                    if not counts[slot] and rgb.data_ptr() != frame.GetPtrToPlane(0):
                        raise RuntimeError("DLPack tensor does not share the decoder's RGB buffer")
                else:
                    rgb = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).to("cuda")
                if tuple(rgb.shape) != (3, 1080, 1920) or rgb.dtype != torch.uint8 or not rgb.is_cuda:
                    raise RuntimeError(f"Unexpected GPU frame: {rgb.shape} {rgb.dtype} {rgb.device}")
                resized = interpolate(rgb[None].float(), size=(720, 1280), mode="bilinear", align_corners=False)
                stream.synchronize()
                counts[slot] += 1
                del resized, rgb
        if not stop.is_set():
            raise RuntimeError("RTSP feed ended before measurement completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("software", "nvdec"))
    parser.add_argument("--streams", required=True, type=int)
    parser.add_argument("--seconds", type=int, default=12)
    args = parser.parse_args()
    ingest = load_config(args.config).ingest
    if ingest.mode != "rtsp" or not 1 <= args.streams <= len(ingest.streams) or args.seconds < 1:
        parser.error("A valid RTSP stream count and positive measurement time are required")
    nvcodec = None
    if args.backend == "nvdec":
        import PyNvVideoCodec as nvcodec
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    counts = [0] * args.streams
    stop = threading.Event()
    proc = psutil.Process()
    samples = []
    with ThreadPoolExecutor(args.streams) as pool:
        jobs = [pool.submit(read_stream, spec.url, nvcodec, stop, counts, slot)
                for slot, spec in enumerate(ingest.streams[:args.streams])]
        try:
            deadline = time.perf_counter() + 90
            while min(counts) < 8:
                for job in jobs:
                    if job.done():
                        job.result()
                if time.perf_counter() > deadline:
                    raise RuntimeError("Timed out waiting for all streams")
                time.sleep(0.1)
            time.sleep(5)
            start = time.perf_counter()
            before = np.array(counts)
            proc.cpu_percent()
            for second in range(args.seconds):
                time.sleep(max(0, start + second + 1 - time.perf_counter()))
                for job in jobs:
                    if job.done():
                        job.result()
                samples.append((pynvml.nvmlDeviceGetDecoderUtilization(gpu)[0],
                                pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20,
                                proc.cpu_percent() / (os.cpu_count() or 1)))
            fps = (np.array(counts) - before) / (time.perf_counter() - start)
            if min(fps) <= 0:
                raise RuntimeError("A stream stalled during the measurement")
            dec, vram, cpu = np.asarray(samples).T
            print(json.dumps(dict(backend=args.backend, streams=args.streams, per_camera=round(fps.mean(), 2),
                                  slowest=round(fps.min(), 2), decoder_pct=round(dec.mean(), 1),
                                  peak_device_mib=round(vram.max()), process_cpu_pct=round(cpu.mean(), 1))),
                  flush=True)
        finally:
            stop.set()


if __name__ == "__main__":
    main()
