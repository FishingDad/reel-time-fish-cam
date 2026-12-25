"""Video input: USB capture device (by index) or a video file for testing."""
from __future__ import annotations

import glob
import os
import sys
import time

import cv2


def list_cameras(max_index: int = 8) -> list:
    found = []
    if sys.platform.startswith("linux"):
        nodes = sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "") or 0))
        indices = [int(p.replace("/dev/video", "")) for p in nodes]
    else:
        indices = list(range(max_index))
    for i in indices[:max_index] if not sys.platform.startswith("linux") else indices:
        cap = _open_index(i)
        if cap is not None and cap.isOpened():
            ok, frame = cap.read()
            name = ""
            if sys.platform.startswith("linux"):
                try:
                    with open(f"/sys/class/video4linux/video{i}/name") as fh:
                        name = fh.read().strip()
                except OSError:
                    pass
            if ok and frame is not None:
                found.append({"index": i, "name": name, "width": frame.shape[1], "height": frame.shape[0]})
            cap.release()
    return found


def _open_index(i: int):
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(i)


class Source:
    def __init__(self, source: str, realtime_file: bool = False):
        self.spec = str(source)
        self.is_file = False
        self.realtime_file = realtime_file
        if self.spec == "auto":
            cams = list_cameras()
            if not cams:
                raise RuntimeError("no camera found; run 'fishcam cameras' or set source to a video file")
            self.spec = str(cams[-1]["index"] if len(cams) > 1 else cams[0]["index"])
        if self.spec.isdigit():
            self.cap = _open_index(int(self.spec))
            # Ask for the native composite size; the driver picks the closest.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        else:
            if not os.path.isfile(self.spec):
                raise FileNotFoundError(self.spec)
            self.cap = cv2.VideoCapture(self.spec)
            self.is_file = True
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open source {self.spec}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self.fps <= 1 or self.fps > 120:
            self.fps = 30.0
        self.index = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.index += 1
        return frame

    def position_seconds(self) -> float:
        if self.is_file:
            return max(0.0, (self.index - 1) / self.fps)
        return time.monotonic()

    def release(self):
        self.cap.release()
