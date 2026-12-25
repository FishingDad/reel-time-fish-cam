"""Phone view: a tiny password-protected web page showing the live picture and status.

It listens on the Pi's own network (your home Wi-Fi or a phone hotspot). It is not exposed to
the public internet unless someone forwards a port, which should not be done.
HTTP Basic auth over plain HTTP is fine on a private network, not on the internet.
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("fishcam.web")

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fish camera</title>
<style>body{font-family:sans-serif;margin:12px;background:#111;color:#eee}
img{width:100%;max-width:720px;background:#000;border:1px solid #444}
table{border-collapse:collapse}td{padding:3px 10px 3px 0;vertical-align:top}</style></head>
<body><h2>Fish camera</h2>
<img id="p" src="preview.jpg" alt="live picture">
<table id="s"></table>
<script>
function refresh(){document.getElementById('p').src='preview.jpg?t='+Date.now();
fetch('status.json').then(r=>r.json()).then(j=>{let h='';for(const k in j){h+='<tr><td>'+k+'</td><td>'+JSON.stringify(j[k])+'</td></tr>';}
document.getElementById('s').innerHTML=h;}).catch(e=>{});}
setInterval(refresh,2000);refresh();
</script></body></html>"""


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None
        self.status = {"state": "starting"}

    def set_preview(self, jpeg: bytes):
        with self.lock:
            self.jpeg = jpeg

    def update(self, **kw):
        with self.lock:
            self.status.update(kw)

    def snapshot(self):
        with self.lock:
            return self.jpeg, dict(self.status)


def make_handler(state: SharedState, user: str, password: str):
    expected = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _auth_ok(self):
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got, expected)

        def do_GET(self):
            if not self._auth_ok():
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="fishcam"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            path = self.path.split("?")[0]
            jpeg, status = state.snapshot()
            if path in ("/", "/index.html"):
                body = PAGE.encode()
                ctype = "text/html; charset=utf-8"
            elif path == "/preview.jpg":
                if jpeg is None:
                    self.send_error(503, "no picture yet")
                    return
                body, ctype = jpeg, "image/jpeg"
            elif path == "/status.json":
                body = json.dumps(status, indent=1).encode()
                ctype = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return H


def start_web(cfg, state: SharedState):
    if not cfg.web_enabled:
        return None
    if not cfg.web_password:
        log.warning("phone view disabled: set web_password in the config to turn it on")
        return None
    srv = ThreadingHTTPServer((cfg.web_bind, int(cfg.web_port)), make_handler(state, cfg.web_user, cfg.web_password))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    log.info("phone view on port %d (password protected)", cfg.web_port)
    return srv
