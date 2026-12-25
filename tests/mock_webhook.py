"""Local mock of a webhook endpoint for testing the alert sender.

    python tests/mock_webhook.py --port 8765 --key testkey --out /tmp/mock

Records each request (headers except Authorization, body size, parsed JSON with
image data replaced by its decoded length) and checks the payload shape.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def validate(payload: dict) -> list:
    errs = []
    for k in ("event_id", "captured_at", "duration_seconds", "detector_confidence", "images"):
        if k not in payload:
            errs.append(f"missing {k}")
    imgs = payload.get("images", [])
    if not isinstance(imgs, list) or len(imgs) > 3:
        errs.append("images must be a list of up to 3")
    for im in imgs if isinstance(imgs, list) else []:
        if im.get("mime_type") != "image/jpeg":
            errs.append("mime_type")
        try:
            raw = base64.b64decode(im.get("data_base64", ""), validate=True)
            if not raw.startswith(b"\xff\xd8"):
                errs.append("not jpeg")
        except Exception:
            errs.append("bad base64")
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
                    rec["image_bytes"] = [len(base64.b64decode(i["data_base64"])) for i in payload.get("images", [])]
                    if mock.out:
                        os.makedirs(mock.out, exist_ok=True)
                        for i, im in enumerate(payload.get("images", [])):
                            with open(os.path.join(mock.out, f"{payload.get('event_id')}_{i}.jpg"), "wb") as fh:
                                fh.write(base64.b64decode(im["data_base64"]))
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
