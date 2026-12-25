"""Measure CPU time and peak memory of the detector on this machine.

    python tools/benchmark.py clip1.mp4 clip2.webm ...

Reports wall time, process CPU time (all threads), analysed frames, neural runs,
and peak resident memory. Numbers from a PC are NOT Raspberry Pi measurements.
"""
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from fishcam.config import Config  # noqa: E402
from fishcam.pipeline import Pipeline  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bench(path, detector, data_dir):
    cfg = Config(data_dir=data_dir, detector=detector, model_path=os.path.join(ROOT, "models", "yolov8n_fish_gray.onnx"))
    pipe = Pipeline(cfg, ROOT)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / cfg.process_fps)))
    i = 0
    w0, c0 = time.perf_counter(), time.process_time()
    video_s = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            pipe.process(f, i / fps)
        i += 1
    pipe.finish(i / fps)
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    video_s = i / fps
    st = pipe.stats
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return {
        "clip": os.path.basename(path), "detector": pipe.detector.mode, "video_seconds": round(video_s, 1),
        "frames_analysed": st["frames"], "neural_runs": st["neural_runs"],
        "neural_ms_avg": round(st["neural_ms_total"] / st["neural_runs"], 1) if st["neural_runs"] else None,
        "wall_s": round(wall, 2), "cpu_s": round(cpu, 2),
        "cpu_ms_per_analysed_frame": round(1000 * cpu / max(1, st["frames"]), 1),
        "cpu_seconds_per_video_second": round(cpu / max(0.1, video_s), 3),
        "peak_rss_mb": round(rss, 1), "alerts": st["alerts"],
    }


if __name__ == "__main__":
    det = "auto"
    args = sys.argv[1:]
    if args and args[0].startswith("--detector="):
        det = args.pop(0).split("=", 1)[1]
    out = [bench(p, det, f"/tmp/fishcam-bench/{det}/{os.path.basename(p)}") for p in args]
    print(json.dumps(out, indent=1))
