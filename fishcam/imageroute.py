"""Image routes: where alert photos are uploaded so the webhook can carry short links.

The webhook that receives alerts only passes on a small body, so the photos
themselves go somewhere else first, and the webhook body carries https links.

Routes are chosen with the config key "image_route":
  "ntfy"  (default) upload each photo as an attachment to an ntfy server
                    (https://ntfy.sh by default, or a self-hosted ntfy server).

To add another route, write a class with the same upload() method and add it
to ROUTES.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

log = logging.getLogger("fishcam.imageroute")

TOPIC_CHARS = re.compile(r"^[-_A-Za-z0-9]{1,64}$")


class UploadError(Exception):
    """Upload failed. permanent=True means retrying will not help (bad config)."""

    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


def _is_local(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def check_https(url: str, what: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname and _is_local(parts.hostname):
        return  # only for local tests
    raise UploadError(f"{what} must be an https URL", permanent=True)


class NtfyRoute:
    """Uploads photos as ntfy attachments with PUT <server>/<topic>.

    The upload response contains attachment.url (https://<server>/file/<random id>.jpg)
    and attachment.expires (Unix time). Anyone holding that link can download the
    photo until it expires; ntfy.sh deletes attachments after 3 hours.
    """

    name = "ntfy"

    def __init__(self, cfg):
        self.cfg = cfg
        self.server = (cfg.ntfy_server or "https://ntfy.sh").rstrip("/")
        check_https(self.server, "ntfy_server")
        self.default_lifetime = float(cfg.ntfy_link_lifetime_seconds)

    # -- topic -------------------------------------------------------------
    def topic_file(self) -> Path:
        return self.cfg.data_path() / "ntfy_topic"

    def topic(self) -> str:
        if self.cfg.ntfy_topic:
            if not TOPIC_CHARS.match(self.cfg.ntfy_topic):
                raise UploadError("ntfy_topic may only contain letters, digits, - and _", permanent=True)
            return self.cfg.ntfy_topic
        f = self.topic_file()
        if f.exists():
            t = f.read_text().strip()
            if TOPIC_CHARS.match(t):
                return t
        # 32 random characters from a 62-character alphabet: not guessable.
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        t = "fc" + "".join(secrets.choice(alphabet) for _ in range(32))
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(f), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(t + "\n")
        log.info("created a new random ntfy topic and saved it to %s", f)
        return t

    def _headers(self, filename: str) -> dict:
        h = {
            "Filename": filename,
            "Content-Type": "image/jpeg",
            "Title": "Fish camera photo",
            "User-Agent": "fishcam/1.0",
        }
        token = self.cfg.resolved_ntfy_token()
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def upload(self, filename: str, data: bytes) -> dict:
        """Upload one photo. Returns {"url", "expires", "route"}."""
        url = f"{self.server}/{self.topic()}"
        try:
            r = requests.put(url, data=data, headers=self._headers(filename),
                             timeout=self.cfg.upload_timeout_seconds)
        except requests.RequestException as e:
            raise UploadError(f"upload failed: {type(e).__name__}")
        if r.status_code in (401, 403):
            raise UploadError(f"upload rejected: HTTP {r.status_code} (check ntfy token or topic access)")
        if not 200 <= r.status_code < 300:
            raise UploadError(f"upload failed: HTTP {r.status_code}")
        try:
            msg = r.json()
            att = msg.get("attachment") or {}
            link = att["url"]
        except Exception:
            raise UploadError("upload response had no attachment link")
        check_https(link, "attachment link")
        expires = att.get("expires")
        if not isinstance(expires, (int, float)):
            expires = time.time() + self.default_lifetime
        return {"url": link, "expires": float(expires), "route": self.name}


ROUTES = {"ntfy": NtfyRoute}


def make_route(cfg):
    name = (cfg.image_route or "ntfy").strip().lower()
    if name not in ROUTES:
        raise UploadError(f"unknown image_route {name!r}; known routes: {', '.join(sorted(ROUTES))}", permanent=True)
    return ROUTES[name](cfg)


def download(url: str, timeout: float, max_bytes: int = 10_000_000) -> bytes:
    check_https(url, "image link")
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "fishcam/1.0"}, stream=True)
    if r.status_code != 200:
        raise UploadError(f"download check failed: HTTP {r.status_code}")
    buf = bytearray()
    for chunk in r.iter_content(65536):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadError("download check failed: file too large")
    return bytes(buf)


def link_is_live(entry: dict, margin_seconds: float, now: float | None = None) -> bool:
    """True if a stored upload exists and will stay downloadable for at least margin_seconds."""
    if not entry or not entry.get("url"):
        return False
    now = time.time() if now is None else now
    return float(entry.get("expires", 0)) - now > margin_seconds


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))
