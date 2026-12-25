"""Alert sender and on-disk queue.

The webhook payload is built in ONE place, build_payload(), so the format can
change without touching the rest of the program.

Current agreed body:
  {
    "event_id": "...",              unique, so retries can be recognised
    "captured_at": "ISO 8601 with offset",
    "duration_seconds": 12.4,
    "detector_confidence": 0.81,
    "images": [{"filename": "...", "mime_type": "image/jpeg", "data_base64": "..."}]
  }
Extra fields are only added when the clock was not synchronised
(clock_synced=false, captured_at_note), so a wrong time is never sent unmarked.

Auth: Authorization: Bearer <key>. The key is read from the environment or the
local config and is never logged.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests

log = logging.getLogger("fishcam.alerts")


def encode_jpeg(img: np.ndarray, width: int, quality: int) -> bytes:
    h, w = img.shape[:2]
    if width and w > width:
        img = cv2.resize(img, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def build_payload(event: dict, images: list, cfg) -> dict:
    """Build the webhook JSON body. images: list of (filename, jpeg_bytes)."""
    payload = {
        "event_id": event["event_id"],
        "captured_at": event["captured_at"],
        "duration_seconds": round(float(event.get("duration_seconds", 0.0)), 1),
        "detector_confidence": round(float(event.get("detector_confidence", 0.0)), 3),
        "images": [
            {
                "filename": name,
                "mime_type": "image/jpeg",
                "data_base64": base64.b64encode(data).decode("ascii"),
            }
            for name, data in images[:3]
        ],
    }
    if not event.get("clock_synced", True):
        payload["clock_synced"] = False
        payload["captured_at_note"] = event.get(
            "captured_at_note", "Clock was not synchronised when this was captured; the time may be wrong."
        )
    return payload


def build_payload_fitting(event: dict, originals: list, cfg) -> tuple[dict, int]:
    """Encode images with the configured size/quality, shrinking if the body is too big."""
    width, quality = int(cfg.alert_image_width), int(cfg.alert_jpeg_quality)
    count = max(0, min(3, int(cfg.alert_image_count)))
    chosen = originals[:count]
    for _ in range(8):
        images = []
        for name, img in chosen:
            images.append((name, encode_jpeg(img, width, quality)))
        payload = build_payload(event, images, cfg)
        size = len(json.dumps(payload).encode("utf-8"))
        if size <= cfg.alert_max_body_bytes:
            return payload, size
        if len(chosen) > 1:
            chosen = chosen[: len(chosen) - 1]
        elif quality > 35:
            quality -= 10
        else:
            width = int(width * 0.75)
    return payload, size


def new_event_id(prefix: str = "fish") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


class AlertQueue:
    """Each alert is a folder under data/queue/<event_id>/ holding event.json and the JPEGs to send.
    Sent alerts move to data/sent/, permanently failed ones to data/failed/."""

    def __init__(self, data_dir: Path):
        self.root = Path(data_dir)
        self.queue = self.root / "queue"
        self.sent = self.root / "sent"
        self.failed = self.root / "failed"
        for d in (self.queue, self.sent, self.failed):
            d.mkdir(parents=True, exist_ok=True)

    def enqueue(self, event: dict, jpeg_files: list) -> Path:
        d = self.queue / event["event_id"]
        d.mkdir(parents=True, exist_ok=True)
        names = []
        for src in jpeg_files:
            src = Path(src)
            shutil.copy2(src, d / src.name)
            names.append(src.name)
        meta = dict(event)
        meta["image_files"] = names
        meta.setdefault("attempts", 0)
        meta.setdefault("next_attempt", 0)
        tmp = d / "event.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        os.replace(tmp, d / "event.json")
        return d

    def pending(self) -> list:
        return sorted(p for p in self.queue.iterdir() if (p / "event.json").exists())

    def counts(self) -> dict:
        def n(d):
            return sum(1 for p in d.iterdir() if p.is_dir()) if d.exists() else 0
        return {"queued": n(self.queue), "sent": n(self.sent), "failed": n(self.failed)}


class Sender:
    def __init__(self, cfg, queue: AlertQueue):
        self.cfg = cfg
        self.queue = queue
        self.last_result = ""

    def _post(self, payload: dict) -> tuple[int, str]:
        key = self.cfg.resolved_webhook_key()
        headers = {"Content-Type": "application/json", "User-Agent": "fishcam/1.0"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps(payload).encode("utf-8")
        r = requests.post(self.cfg.webhook_url, data=body, headers=headers, timeout=self.cfg.webhook_timeout_seconds)
        return r.status_code, r

    def send_dir(self, d: Path) -> str:
        """Returns 'sent', 'retry', 'failed' or 'dry'."""
        meta = json.loads((d / "event.json").read_text())
        originals = []
        for name in meta.get("image_files", []):
            img = cv2.imread(str(d / name))
            if img is not None:
                originals.append((name, img))
        payload, size = build_payload_fitting(meta, originals, self.cfg)
        if self.cfg.dry_run:
            log.info("dry-run: would send event_id=%s images=%d body_bytes=%d",
                     meta["event_id"], len(payload["images"]), size)
            self.last_result = f"dry-run {meta['event_id']}"
            return "dry"
        if not self.cfg.webhook_url:
            log.warning("no webhook_url configured; keeping event %s in queue", meta["event_id"])
            self.last_result = "no webhook url"
            return "retry"
        status = None
        err = ""
        try:
            status, body = self._post(payload)
        except requests.RequestException as e:
            err = type(e).__name__
        meta["attempts"] = int(meta.get("attempts", 0)) + 1
        if status is not None and 200 <= status < 300:
            log.info("alert sent event_id=%s http_status=%s body_bytes=%d images=%d attempts=%d",
                     meta["event_id"], status, size, len(payload["images"]), meta["attempts"])
            meta["sent_status"] = status
            (d / "event.json").write_text(json.dumps(meta, indent=2))
            shutil.move(str(d), str(self.queue.sent / d.name))
            self.last_result = f"sent {meta['event_id']} HTTP {status}"
            return "sent"
        permanent = status in (400, 401, 403, 404, 405, 410, 413)
        log.warning("alert not delivered event_id=%s http_status=%s error=%s body_bytes=%d attempts=%d%s",
                    meta["event_id"], status, err, size, meta["attempts"],
                    " (permanent)" if permanent else "")
        if permanent or meta["attempts"] >= self.cfg.max_attempts:
            meta["failed_status"] = status
            (d / "event.json").write_text(json.dumps(meta, indent=2))
            shutil.move(str(d), str(self.queue.failed / d.name))
            self.last_result = f"failed {meta['event_id']} HTTP {status}"
            return "failed"
        delay = min(self.cfg.retry_max_seconds,
                    self.cfg.retry_base_seconds * (2 ** min(10, meta["attempts"] - 1)))
        meta["next_attempt"] = time.time() + delay
        (d / "event.json").write_text(json.dumps(meta, indent=2))
        self.last_result = f"retry {meta['event_id']} HTTP {status} {err}".strip()
        return "retry"

    def flush(self, force: bool = False) -> dict:
        results = {"sent": 0, "retry": 0, "failed": 0, "dry": 0}
        for d in self.queue.pending():
            try:
                meta = json.loads((d / "event.json").read_text())
            except Exception:
                continue
            if not force and meta.get("next_attempt", 0) > time.time():
                continue
            results[self.send_dir(d)] += 1
            if self.cfg.dry_run:
                break_dry = True  # leave dry-run alerts queued so nothing is lost
        return results
