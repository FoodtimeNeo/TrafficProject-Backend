"""Run independent camera trackers concurrently; retain the packed camera order."""

from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np


def track_batch(engine, pool: ThreadPoolExecutor | None, workers, slots, timestamps,
                offsets, detections, predict_flags=None):
    method = engine.process_batch if predict_flags is None else engine.process_batch_with_flags
    if pool is None or len(slots) < workers or len(np.unique(slots)) != len(slots):
        flags = () if predict_flags is None else (predict_flags,)
        return method(slots, timestamps, offsets, detections, *flags)

    jobs = []
    for i in range(workers):
        start = i * len(slots) // workers
        stop = (i + 1) * len(slots) // workers
        first, last = offsets[start], offsets[stop]
        flags = () if predict_flags is None else (predict_flags[start:stop],)
        jobs.append(pool.submit(method, slots[start:stop], timestamps[start:stop],
                                offsets[start:stop + 1] - first, detections[first:last], *flags))
    wait(jobs)
    parts = [job.result() for job in jobs]
    offsets_by_group, floats, integers, summaries = zip(*parts)
    counts = np.concatenate([np.diff(group) for group in offsets_by_group])
    merged = np.zeros(len(slots) + 1, dtype=np.int32)
    np.cumsum(counts, out=merged[1:])
    return merged, np.concatenate(floats), np.concatenate(integers), np.concatenate(summaries)
