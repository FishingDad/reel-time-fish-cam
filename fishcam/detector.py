"""Fish detection: cheap motion gate first, neural detector only on candidate frames.

Neural model: NOAA/DOC "YOLOv8n Fish Detector | Grayscale"
(https://huggingface.co/akridge/yolo8-fish-detector-grayscale), exported to ONNX
and run with ONNX Runtime, which publishes ARM64 (aarch64) wheels.
The model takes a 3-channel image, so greyscale frames (IR mode) are copied
into all three channels, which matches how it was trained.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger("fishcam.detector")


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    def as_list(self):
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1), round(self.conf, 3)]


@dataclass
class FrameResult:
    fish: bool = False
    confidence: float = 0.0
    source: str = "none"          # neural | motion | none
    boxes: list = field(default_factory=list)
    motion_candidate: bool = False
    motion_blobs: list = field(default_factory=list)
    camera_moved: bool = False
    neural_ran: bool = False
    neural_ms: float = 0.0


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class MotionGate:
    """Background subtraction with sway compensation and particle rejection."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=150, varThreshold=cfg.motion_var_threshold, detectShadows=False
        )
        self.prev = None
        self.n = 0
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.win = None

    def _align(self, gray: np.ndarray) -> np.ndarray:
        """Undo small camera sway by shifting the frame back onto the previous one."""
        if self.prev is None:
            return gray
        g1 = np.float32(self.prev)
        g2 = np.float32(gray)
        if self.win is None or self.win.shape != g1.shape:
            self.win = cv2.createHanningWindow((g1.shape[1], g1.shape[0]), cv2.CV_32F)
        try:
            (dx, dy), resp = cv2.phaseCorrelate(g1, g2, self.win)
        except cv2.error:
            return gray
        if resp < 0.05 or (abs(dx) < 0.3 and abs(dy) < 0.3) or abs(dx) > 40 or abs(dy) > 40:
            return gray
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(gray, m, (gray.shape[1], gray.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def apply(self, frame: np.ndarray):
        cfg = self.cfg
        h0, w0 = frame.shape[:2]
        scale = cfg.proc_width / float(w0)
        small = cv2.resize(frame, (cfg.proc_width, max(1, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        aligned = self._align(gray)
        self.prev = gray
        self.n += 1
        mask = self.bg.apply(aligned)
        if self.n <= cfg.warmup_frames:
            return False, [], False
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        frac = float(np.count_nonzero(mask)) / mask.size
        if frac > cfg.global_motion_frac:
            return False, [], True
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = mask.size
        blobs = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < cfg.motion_min_area * area or a > cfg.motion_max_area * area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if max(w, h) < 6:
                continue
            blobs.append([x / scale, y / scale, (x + w) / scale, (y + h) / scale, a / area])
        return bool(blobs), blobs, False


class NeuralDetector:
    def __init__(self, model_path: str, conf: float, threads: int = 2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 416
        self.conf = conf

    def _letterbox(self, img):
        h, w = img.shape[:2]
        s = self.size
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        top, left = (s - nh) // 2, (s - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def detect(self, frame: np.ndarray) -> list:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)  # model trained on greyscale
        canvas, r, left, top = self._letterbox(img)
        x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {self.input_name: x})[0][0]  # (5, N) for one class
        preds = out.T
        scores = preds[:, 4]
        keep = scores >= self.conf
        preds, scores = preds[keep], scores[keep]
        if len(preds) == 0:
            return []
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf, 0.5)
        result = []
        for i in np.array(idx).reshape(-1):
            bx, by, bw, bh = boxes[i]
            x1 = (bx - left) / r
            y1 = (by - top) / r
            x2 = (bx + bw - left) / r
            y2 = (by + bh - top) / r
            result.append(Box(float(x1), float(y1), float(x2), float(y2), float(scores[i])))
        result.sort(key=lambda b: -b.conf)
        return result


class FishDetector:
    """Motion gate + optional neural confirmation, with motion-only fallback."""

    def __init__(self, cfg, base_dir: str = "."):
        self.cfg = cfg
        self.gate = MotionGate(cfg)
        self.neural = None
        self.neural_error = ""
        self._cand_count = 0
        self._tracks: list = []  # motion-only fallback tracks
        mode = cfg.detector
        if mode in ("auto", "neural"):
            path = cfg.model_path
            if not os.path.isabs(path):
                path = os.path.join(base_dir, path)
            try:
                self.neural = NeuralDetector(path, cfg.neural_conf, cfg.neural_threads)
                log.info("neural fish detector loaded: %s", path)
            except Exception as e:  # missing model, missing onnxruntime, bad file
                self.neural_error = f"{type(e).__name__}: {e}"
                if mode == "neural":
                    raise
                log.warning("neural detector unavailable (%s); using motion-only fallback", self.neural_error)

    @property
    def mode(self) -> str:
        return "neural" if self.neural is not None else "motion"

    def _motion_fallback(self, blobs, shape) -> tuple[bool, float]:
        """Accept a blob only if something similar was moving nearby in recent frames,
        and reject blobs that never move (stuck debris) ."""
        h, w = shape[:2]
        diag = (h * h + w * w) ** 0.5
        new_tracks = []
        accepted = False
        best = 0.0
        for b in blobs:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            size = max(b[2] - b[0], b[3] - b[1])
            match = None
            for t in self._tracks:
                d = ((t["cx"] - cx) ** 2 + (t["cy"] - cy) ** 2) ** 0.5
                if d < max(0.08 * diag, 1.5 * size):
                    match = t
                    break
            if match is None:
                match = {"cx": cx, "cy": cy, "hits": 0, "travel": 0.0, "size": size, "age": 0}
            else:
                match["travel"] += ((match["cx"] - cx) ** 2 + (match["cy"] - cy) ** 2) ** 0.5
            match.update(cx=cx, cy=cy, hits=match["hits"] + 1, age=0, size=size)
            new_tracks.append(match)
            moved = match["travel"] > 0.3 * max(size, 1)
            if match["hits"] >= 2 and moved:
                accepted = True
                best = max(best, min(0.6, 0.3 + 0.05 * match["hits"]))
        for t in self._tracks:
            if t not in new_tracks:
                t["age"] += 1
                if t["age"] <= 3:
                    new_tracks.append(t)
        self._tracks = new_tracks
        return accepted, best

    def process(self, frame: np.ndarray) -> FrameResult:
        res = FrameResult()
        cand, blobs, moved = self.gate.apply(frame)
        res.motion_candidate = cand
        res.motion_blobs = blobs
        res.camera_moved = moved
        if self.neural is not None:
            if not cand:
                return res
            self._cand_count += 1
            if (self._cand_count - 1) % max(1, self.cfg.neural_every) != 0:
                return res
            t0 = time.perf_counter()
            boxes = self.neural.detect(frame)
            res.neural_ms = (time.perf_counter() - t0) * 1000
            res.neural_ran = True
            if boxes:
                res.fish = True
                res.confidence = boxes[0].conf
                res.source = "neural"
                res.boxes = boxes
            return res
        # motion-only fallback
        if cand:
            ok, conf = self._motion_fallback(blobs, frame.shape)
            if ok:
                res.fish = True
                res.confidence = conf
                res.source = "motion"
                res.boxes = [Box(*b[:4], conf) for b in blobs]
        else:
            self._motion_fallback([], frame.shape)
        return res
