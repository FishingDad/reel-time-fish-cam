"""Per-visit logic: a fish must persist across several analysed frames before a
visit opens; about 3 sharp, varied full-size captures are saved; one lingering
fish gives one alert thanks to a cooldown."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .alerts import AlertQueue, new_event_id
from .clock import boot_id, clock_synced, now_iso
from .detector import FishDetector, sharpness

log = logging.getLogger("fishcam.pipeline")


def _thumb(gray):
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def select_captures(cands: list, k: int) -> list:
    """cands: dicts with t, sharp, thumb, fish_hit. Prefer frames where the fish was
    confirmed, split the visit into k time slices, take the sharpest in each, and
    swap in a different-looking frame if two picks are near duplicates."""
    if not cands:
        return []
    pool = [c for c in cands if c["fish_hit"]] or cands
    if len(pool) <= k:
        return sorted(pool, key=lambda c: c["t"])
    t0, t1 = pool[0]["t"], pool[-1]["t"]
    span = max(1e-6, t1 - t0)
    picks = []
    for i in range(k):
        lo, hi = t0 + span * i / k, t0 + span * (i + 1) / k
        part = [c for c in pool if lo <= c["t"] <= hi and all(c is not p for p in picks)]
        if part:
            picks.append(max(part, key=lambda c: c["sharp"]))
    # de-duplicate: if two picks look almost the same, replace the less sharp one
    def diff(a, b):
        return float(np.mean(np.abs(a["thumb"] - b["thumb"])))
    changed = True
    guard = 0
    while changed and guard < 10:
        changed = False
        guard += 1
        for i in range(len(picks)):
            for j in range(i + 1, len(picks)):
                if diff(picks[i], picks[j]) < 4.0:
                    worse = i if picks[i]["sharp"] < picks[j]["sharp"] else j
                    alts = [c for c in pool if all(c is not p for p in picks)]
                    alts = [c for c in alts if min(diff(c, p) for n, p in enumerate(picks) if n != worse) >= 4.0]
                    if alts:
                        picks[worse] = max(alts, key=lambda c: c["sharp"])
                        changed = True
    while len(picks) < k:
        alts = [c for c in pool if all(c is not p for p in picks)]
        if not alts:
            break
        picks.append(max(alts, key=lambda c: c["sharp"]))
    return sorted(picks, key=lambda c: c["t"])


class Pipeline:
    def __init__(self, cfg, base_dir: str = ".", queue: AlertQueue | None = None, on_event=None):
        self.cfg = cfg
        self.detector = FishDetector(cfg, base_dir)
        self.data = cfg.data_path()
        self.captures_dir = self.data / "captures"
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.queue = queue or AlertQueue(self.data)
        self.on_event = on_event
        self.recent = deque(maxlen=max(1, cfg.start_window))
        self.state = "idle"
        self.visit = None
        self.misses = 0
        self.last_alert_t = None
        self.last_seen_t = None
        self.boot = boot_id()
        self.stats = {"frames": 0, "visits": 0, "alerts": 0, "suppressed": 0,
                      "neural_runs": 0, "neural_ms_total": 0.0}
        self.last_result = None

    # ---------- visit handling ----------
    def _open_visit(self, t, wall):
        self.state = "visit"
        self.visit = {"start_t": t, "start_wall": wall, "cands": [], "hits": 0, "neural_hits": 0,
                      "best_conf": 0.0, "sources": set(), "last_hit_t": t}
        self.misses = 0
        self.stats["visits"] += 1

    def _add_candidate(self, t, frame, res):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        v = self.visit
        v["cands"].append({"t": t, "frame": frame.copy(), "sharp": sharpness(gray),
                           "thumb": _thumb(gray), "fish_hit": bool(res.fish)})
        if len(v["cands"]) > 400:
            # keep memory bounded on long visits: drop the blurriest half of non-hit frames first
            v["cands"] = sorted(v["cands"], key=lambda c: (c["fish_hit"], c["sharp"]))[len(v["cands"]) // 4:]
            v["cands"].sort(key=lambda c: c["t"])

    def _in_cooldown(self, t) -> bool:
        cfg = self.cfg
        if self.last_alert_t is None:
            return False
        if t - self.last_alert_t >= cfg.cooldown_seconds:
            return False
        if self.last_seen_t is not None and t - self.last_seen_t >= cfg.cooldown_clear_seconds:
            return False
        return True

    def process(self, frame: np.ndarray, t: float, wall: float | None = None):
        """t: seconds on the video/monotonic timeline. wall: unix time for timestamps."""
        cfg = self.cfg
        wall = time.time() if wall is None else wall
        res = self.detector.process(frame)
        self.last_result = res
        self.stats["frames"] += 1
        if res.neural_ran:
            self.stats["neural_runs"] += 1
            self.stats["neural_ms_total"] += res.neural_ms
        finished = None
        if res.fish:
            self.last_seen_t_candidate = t
        if self.state == "idle":
            self.recent.append((t, frame, res, wall))
            hits = sum(1 for r in self.recent if r[2].fish)
            if hits >= cfg.start_hits:
                first = next(r for r in self.recent if r[2].fish)
                self._open_visit(first[0], first[3])
                for (tt, fr, rr, ww) in self.recent:
                    if tt >= first[0]:
                        self._record(tt, fr, rr)
                self.recent.clear()
        else:
            self._record(t, frame, res)
            if res.fish:
                self.misses = 0
            else:
                self.misses += 1
                if self.misses >= cfg.end_misses:
                    finished = self._close_visit(t)
        if res.fish or res.motion_candidate:
            if res.fish:
                self.last_seen_t = t
        return finished

    def _record(self, t, frame, res):
        v = self.visit
        if res.fish:
            v["hits"] += 1
            v["last_hit_t"] = t
            v["best_conf"] = max(v["best_conf"], res.confidence)
            v["sources"].add(res.source)
            if res.source == "neural":
                v["neural_hits"] += 1
        self._add_candidate(t, frame, res)

    def _close_visit(self, t_now):
        cfg = self.cfg
        v = self.visit
        self.state = "idle"
        self.visit = None
        if v is None:
            return None
        duration = max(0.0, v["last_hit_t"] - v["start_t"])
        if duration < cfg.min_visit_seconds and v["hits"] < cfg.start_hits:
            return None
        if self.detector.neural is not None and cfg.neural_required and v["neural_hits"] == 0:
            return None
        picks = select_captures(v["cands"], cfg.captures_per_visit)
        synced = clock_synced(cfg.clock_sync_file)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(v["start_wall"]))
        event_id = new_event_id("fish")
        folder = self.captures_dir / (stamp + ("" if synced else "_CLOCK-UNSYNCED") + "_" + event_id[-8:])
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, c in enumerate(picks, 1):
            p = folder / f"capture_{i}.jpg"
            cv2.imwrite(str(p), c["frame"], [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.jpeg_quality_original)])
            files.append(p)
        captured_at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(v["start_wall"]))
        off = time.strftime("%z", time.localtime(v["start_wall"]))
        captured_at = captured_at + (off[:3] + ":" + off[3:] if off else "")
        event = {
            "event_id": event_id,
            "captured_at": captured_at,
            "duration_seconds": round(duration, 1),
            "detector_confidence": round(v["best_conf"], 3),
            "clock_synced": synced,
            "detector": "+".join(sorted(v["sources"])) or "unknown",
            "fish_frames": v["hits"],
            "captures_dir": str(folder),
        }
        if not synced:
            event["captured_at_note"] = ("Clock was not synchronised when this was captured; "
                                        "captured_at may be wrong. boot=" + self.boot)
        suppressed = self._in_cooldown(v["start_t"])
        event["alert_suppressed_cooldown"] = suppressed
        (folder / "event.json").write_text(json.dumps(event, indent=2))
        if suppressed:
            self.stats["suppressed"] += 1
            log.info("visit saved but alert suppressed by cooldown: %s", folder.name)
        else:
            self.queue.enqueue(event, files)
            self.last_alert_t = t_now
            self.stats["alerts"] += 1
            log.info("alert queued event_id=%s captures=%d confidence=%.2f clock_synced=%s",
                     event_id, len(files), v["best_conf"], synced)
        self._enforce_storage()
        if self.on_event:
            self.on_event(event)
        return event

    def finish(self, t_now):
        if self.state == "visit":
            return self._close_visit(t_now)
        return None

    def _enforce_storage(self):
        cfg = self.cfg
        try:
            folders = sorted([p for p in self.captures_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
            def total():
                return sum(f.stat().st_size for p in folders for f in p.rglob("*") if f.is_file())
            limit = cfg.max_capture_mb * 1024 * 1024
            while folders and (total() > limit or shutil.disk_usage(self.data).free < cfg.min_free_mb * 1024 * 1024):
                old = folders.pop(0)
                shutil.rmtree(old, ignore_errors=True)
        except Exception as e:
            log.warning("storage cleanup failed: %s", e)
