"""Alert sender and on-disk queue.

The webhook payload is built in ONE place, build_payload(), so the format can
change without touching the rest of the program.

The webhook only passes on a small body, so photos are NOT put in the body.
Each photo is uploaded first through the configured image route (see
imageroute.py), the link is downloaded again and compared byte for byte, and
only then is the short webhook body sent:

  {
    "event_id": "...",              unique, so retries can be recognised
    "captured_at": "ISO 8601 with offset",
    "duration_seconds": 12.4,
    "detector_confidence": 0.81,
    "images": [{"filename": "img1.jpg", "mime_type": "image/jpeg", "url": "https://..."}]
  }

Filenames are always neutral (img1.jpg, img2.jpg, img3.jpg). Extra fields are
only added when the clock was not synchronised (clock_synced=false,
captured_at_note), so a wrong time is never sent unmarked.

Auth: Authorization: Bearer <key>. The key is read from the environment or the
local config and is never logged.
"""
from __future__ import annotations

import hashlib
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

from .imageroute import UploadError, download, link_is_live, make_route

log = logging.getLogger("fishcam.alerts")


def encode_jpeg(img: np.ndarray, width: int, quality: int) -> bytes:
    """Resize to the given width (never upscale) and encode as JPEG.
    OpenCV writes no EXIF, so camera metadata such as location is not carried over."""
    h, w = img.shape[:2]
    if width and w > width:
        img = cv2.resize(img, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def neutral_name(i: int) -> str:
    return f"img{i}.jpg"


def build_payload(event: dict, links: list) -> dict:
    """Build the webhook JSON body. links: list of (filename, https url)."""
    payload = {
        "event_id": event["event_id"],
        "captured_at": event["captured_at"],
        "duration_seconds": round(float(event.get("duration_seconds", 0.0)), 1),
        "detector_confidence": round(float(event.get("detector_confidence", 0.0)), 3),
        "images": [
            {"filename": name, "mime_type": "image/jpeg", "url": url}
            for name, url in links[:3]
        ],
    }
    if not event.get("clock_synced", True):
        payload["clock_synced"] = False
        payload["captured_at_note"] = event.get(
            "captured_at_note", "Clock was not synchronised when this was captured; the time may be wrong."
        )
    return payload


def payload_bytes(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def new_event_id(prefix: str = "fish") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        _write_meta(d, meta)
        return d

    def pending(self) -> list:
        return sorted(p for p in self.queue.iterdir() if (p / "event.json").exists())

    def counts(self) -> dict:
        def n(d):
            return sum(1 for p in d.iterdir() if p.is_dir()) if d.exists() else 0
        return {"queued": n(self.queue), "sent": n(self.sent), "failed": n(self.failed)}


def _write_meta(d: Path, meta: dict) -> None:
    tmp = d / "event.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, d / "event.json")


class Sender:
    def __init__(self, cfg, queue: AlertQueue, route=None):
        self.cfg = cfg
        self.queue = queue
        self.last_result = ""
        self._route = route

    @property
    def route(self):
        if self._route is None:
            self._route = make_route(self.cfg)
        return self._route

    # -- photos ------------------------------------------------------------
    def prepare_images(self, d: Path, meta: dict) -> list:
        """Make the alert-size JPEGs once (img1.jpg..) and return [(name, bytes)]."""
        count = max(0, min(3, int(self.cfg.alert_image_count)))
        out = []
        for i, name in enumerate(meta.get("image_files", [])[:count], 1):
            dst = d / ("alert_" + neutral_name(i))
            if not dst.exists():
                img = cv2.imread(str(d / name))
                if img is None:
                    log.warning("cannot read %s for event %s", name, meta.get("event_id"))
                    continue
                dst.write_bytes(encode_jpeg(img, int(self.cfg.alert_image_width), int(self.cfg.alert_jpeg_quality)))
            out.append((neutral_name(i), dst.read_bytes()))
        return out

    def ensure_links(self, d: Path, meta: dict, images: list) -> list:
        """Upload any photo without a live, verified link. Returns [(name, url)].
        Raises UploadError if any photo could not be uploaded and verified."""
        uploads = meta.setdefault("uploads", {})
        margin = float(self.cfg.link_expiry_margin_seconds)
        links = []
        for name, data in images:
            entry = uploads.get(name)
            digest = sha256(data)
            if entry and entry.get("sha256") == digest and entry.get("verified") and \
                    entry.get("route") == self.route.name and link_is_live(entry, margin):
                links.append((name, entry["url"]))
                continue
            if entry and entry.get("url"):
                log.info("re-uploading %s for event %s (link expired, unverified or changed)",
                         name, meta["event_id"])
            res = self.route.upload(name, data)
            got = download(res["url"], float(self.cfg.upload_timeout_seconds))
            if got != data:
                uploads[name] = {"url": res["url"], "expires": res["expires"], "sha256": digest,
                                 "verified": False, "route": res["route"]}
                _write_meta(d, meta)
                raise UploadError(f"download check for {name} returned different bytes")
            uploads[name] = {"url": res["url"], "expires": res["expires"], "sha256": digest,
                             "verified": True, "route": res["route"], "uploaded_at": time.time(),
                             "bytes": len(data)}
            _write_meta(d, meta)
            log.info("uploaded and verified %s for event %s (%d bytes, link expires in %.0f min)",
                     name, meta["event_id"], len(data), (res["expires"] - time.time()) / 60.0)
            links.append((name, res["url"]))
        return links

    # -- webhook -----------------------------------------------------------
    def _post(self, payload: dict):
        key = self.cfg.resolved_webhook_key()
        headers = {"Content-Type": "application/json", "User-Agent": "fishcam/1.0"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = payload_bytes(payload)
        r = requests.post(self.cfg.webhook_url, data=body, headers=headers, timeout=self.cfg.webhook_timeout_seconds)
        return r.status_code, r

    def _schedule_retry(self, d: Path, meta: dict, why: str) -> str:
        delay = min(self.cfg.retry_max_seconds,
                    self.cfg.retry_base_seconds * (2 ** min(10, max(0, meta["attempts"] - 1))))
        meta["next_attempt"] = time.time() + delay
        _write_meta(d, meta)
        self.last_result = f"retry {meta['event_id']} {why}".strip()
        return "retry"

    def _fail(self, d: Path, meta: dict, status, why: str) -> str:
        meta["failed_status"] = status
        meta["failed_reason"] = why
        _write_meta(d, meta)
        shutil.move(str(d), str(self.queue.failed / d.name))
        self.last_result = f"failed {meta['event_id']} {why}"
        return "failed"

    def send_dir(self, d: Path) -> str:
        """Returns 'sent', 'retry', 'failed' or 'dry'."""
        meta = json.loads((d / "event.json").read_text())
        images = self.prepare_images(d, meta)
        if self.cfg.dry_run:
            log.info("dry-run: would upload %d photo(s) and send event_id=%s", len(images), meta["event_id"])
            self.last_result = f"dry-run {meta['event_id']}"
            return "dry"
        if not self.cfg.webhook_url:
            log.warning("no webhook_url configured; keeping event %s in queue", meta["event_id"])
            self.last_result = "no webhook url"
            return "retry"

        # 1. Upload photos and confirm each link returns the same bytes.
        try:
            links = self.ensure_links(d, meta, images)
        except UploadError as e:
            meta["attempts"] = int(meta.get("attempts", 0)) + 1
            log.warning("photos not uploaded event_id=%s: %s attempts=%d; keeping in queue",
                        meta["event_id"], e, meta["attempts"])
            if e.permanent:
                return self._fail(d, meta, None, str(e))
            if meta["attempts"] >= self.cfg.max_attempts:
                return self._fail(d, meta, None, "too many attempts: " + str(e))
            return self._schedule_retry(d, meta, str(e))
        except requests.RequestException as e:
            meta["attempts"] = int(meta.get("attempts", 0)) + 1
            log.warning("photo link check failed event_id=%s: %s; keeping in queue", meta["event_id"], type(e).__name__)
            return self._schedule_retry(d, meta, type(e).__name__)

        # 2. Build the short body and refuse to send anything oversized.
        payload = build_payload(meta, links)
        body = payload_bytes(payload)
        size = len(body)
        if size > int(self.cfg.alert_max_body_bytes):
            meta["attempts"] = int(meta.get("attempts", 0)) + 1
            log.error("webhook body for event %s is %d bytes, over the %d byte limit; not sending",
                      meta["event_id"], size, int(self.cfg.alert_max_body_bytes))
            return self._fail(d, meta, None, f"body too large ({size} bytes)")

        # 3. Send the webhook.
        status = None
        err = ""
        try:
            status, resp = self._post(payload)
        except requests.RequestException as e:
            err = type(e).__name__
        meta["attempts"] = int(meta.get("attempts", 0)) + 1
        if status is not None and 200 <= status < 300:
            log.info("alert sent event_id=%s http_status=%s body_bytes=%d images=%d attempts=%d",
                     meta["event_id"], status, size, len(payload["images"]), meta["attempts"])
            meta["sent_status"] = status
            meta["sent_body_bytes"] = size
            _write_meta(d, meta)
            shutil.move(str(d), str(self.queue.sent / d.name))
            self.last_result = f"sent {meta['event_id']} HTTP {status}"
            return "sent"
        permanent = status in (400, 401, 403, 404, 405, 410, 413)
        log.warning("alert not delivered event_id=%s http_status=%s error=%s body_bytes=%d attempts=%d%s",
                    meta["event_id"], status, err, size, meta["attempts"],
                    " (permanent)" if permanent else "")
        if permanent:
            return self._fail(d, meta, status, f"HTTP {status}")
        if meta["attempts"] >= self.cfg.max_attempts:
            return self._fail(d, meta, status, "too many attempts")
        return self._schedule_retry(d, meta, f"HTTP {status} {err}")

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
        return results
