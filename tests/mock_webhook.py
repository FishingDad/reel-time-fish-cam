"""Local mocks for testing the alert sender. No network is used.

Mock       a webhook endpoint that records each request and checks the payload shape.
MockNtfy   an ntfy-like upload server: PUT /<topic> stores the body and answers with
           {"attachment": {"url": ..., "expires": ...}}; GET /file/<id>.jpg returns it.

    python tests/mock_webhook.py --port 8765 --key testkey --out /tmp/mock
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


def validate(payload: dict) -> list:
    errs = []
    for k in ("event_id", "captured_at", "duration_seconds", "detector_confidence", "images"):
        if k not in payload:
            errs.append(f"missing {k}")
    imgs = payload.get("images", [])
    if not isinstance(imgs, list) or len(imgs) > 3:
        errs.append("images must be a list of up to 3")
    for im in imgs if isinstance(imgs, list) else []:
        if set(im) != {"filename", "mime_type", "url"}:
            errs.append(f"image keys {sorted(im)}")
        if im.get("mime_type") != "image/jpeg":
            errs.append("mime_type")
        if im.get("filename") not in ("img1.jpg", "img2.jpg", "img3.jpg"):
            errs.append("filename not neutral")
        url = im.get("url", "")
        if not isinstance(url, str) or not (url.startswith("https://") or url.startswith("http://127.0.0.1")):
            errs.append("url")
    if "data_base64" in json.dumps(payload):
        errs.append("data_base64 present")
    return errs


class Mock:
    def __init__(self, key="testkey", status=200, out=None):
        self.key = key
        self.status = status
        self.out = out
        self.requests = []
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                auth = self.headers.get("Authorization", "")
                rec = {"path": self.path, "body_bytes": len(body),
                       "auth_ok": auth == f"Bearer {mock.key}",
                       "content_type": self.headers.get("Content-Type")}
                try:
                    payload = json.loads(body)
                    rec["errors"] = validate(payload)
                    rec["event_id"] = payload.get("event_id")
                    rec["captured_at"] = payload.get("captured_at")
                    rec["clock_synced"] = payload.get("clock_synced", True)
                    rec["image_count"] = len(payload.get("images", []))
                    rec["urls"] = [i.get("url") for i in payload.get("images", [])]
                    rec["filenames"] = [i.get("filename") for i in payload.get("images", [])]
                    rec["payload"] = payload
                except Exception as e:
                    rec["errors"] = [f"bad json: {e}"]
                mock.requests.append(rec)
                code = mock.status if rec["auth_ok"] else 401
                self.send_response(code)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        self.handler = H
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/hook"

    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class MockNtfy:
    def __init__(self, lifetime=10800, fail_uploads=0, corrupt_download=False):
        self.lifetime = lifetime
        self.fail_uploads = fail_uploads      # fail this many uploads with HTTP 503
        self.corrupt_download = corrupt_download
        self.files = {}
        self.uploads = []
        self.downloads = []
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_PUT(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                topic = urlsplit(self.path).path.strip("/")
                if mock.fail_uploads > 0:
                    mock.fail_uploads -= 1
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                fid = uuid.uuid4().hex[:10]
                name = self.headers.get("Filename", "attachment.bin")
                mock.files[fid] = body
                mock.uploads.append({"topic": topic, "filename": name, "bytes": len(body),
                                     "content_type": self.headers.get("Content-Type"), "id": fid})
                expires = int(time.time() + mock.lifetime)
                resp = json.dumps({"id": fid, "topic": topic, "attachment": {
                    "name": name, "type": "image/jpeg", "size": len(body), "expires": expires,
                    "url": f"http://127.0.0.1:{mock.port}/file/{fid}.jpg"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def do_GET(self):
                path = urlsplit(self.path).path
                fid = path.rsplit("/", 1)[-1].split(".")[0]
                mock.downloads.append(fid)
                data = mock.files.get(fid)
                if data is None or not path.startswith("/file/"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if mock.corrupt_download:
                    data = data[:-1] + bytes([data[-1] ^ 0xFF])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.handler = H
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def expire_all(self):
        self.files.clear()

    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--key", default="testkey")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = Mock(a.key, out=a.out)
    m.server.server_close()
    m.server = ThreadingHTTPServer(("127.0.0.1", a.port), m.handler)
    m.port = a.port
    print(f"mock webhook on http://127.0.0.1:{a.port}/hook")
    m.server.serve_forever()
