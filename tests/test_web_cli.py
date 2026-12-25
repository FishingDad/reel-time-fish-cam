import base64
import json
import os
import socket
import urllib.error
import urllib.request

from fishcam.cli import main
from fishcam.config import Config
from fishcam.webstatus import SharedState, start_web


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def get(url, auth=None):
    req = urllib.request.Request(url)
    if auth:
        req.add_header("Authorization", "Basic " + base64.b64encode(auth.encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_phone_view_requires_password():
    port = free_port()
    cfg = Config(web_bind="127.0.0.1", web_port=port, web_password="pw", web_user="fish")
    st = SharedState()
    st.set_preview(b"\xff\xd8jpeg")
    st.update(state="idle")
    srv = start_web(cfg, st)
    try:
        base = f"http://127.0.0.1:{port}"
        assert get(base + "/")[0] == 401
        assert get(base + "/", "fish:wrong")[0] == 401
        code, body = get(base + "/status.json", "fish:pw")
        assert code == 200 and json.loads(body)["state"] == "idle"
        assert get(base + "/preview.jpg", "fish:pw") == (200, b"\xff\xd8jpeg")
    finally:
        srv.shutdown()


def test_phone_view_off_without_password():
    cfg = Config(web_port=free_port(), web_password="")
    assert start_web(cfg, SharedState()) is None


def test_send_test_alert_dry_run(tmp_path, capsys):
    cfgp = tmp_path / "config.json"
    cfgp.write_text(json.dumps({"data_dir": str(tmp_path / "data"), "webhook_url": "https://example.invalid/hook"}))
    import cv2
    import numpy as np
    img = tmp_path / "s.jpg"
    cv2.imwrite(str(img), np.full((100, 160, 3), 128, np.uint8))
    rc = main(["--config", str(cfgp), "send-test-alert", "--images", str(img), "--small", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "event_id=TEST-" in out and "nothing uploaded or sent" in out


def test_send_test_alert_refuses_without_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FISHCAM_WEBHOOK_KEY", raising=False)
    cfgp = tmp_path / "config.json"
    cfgp.write_text(json.dumps({"data_dir": str(tmp_path / "data"), "webhook_url": "https://example.invalid/hook"}))
    import cv2
    import numpy as np
    img = tmp_path / "s.jpg"
    cv2.imwrite(str(img), np.full((100, 160, 3), 128, np.uint8))
    rc = main(["--config", str(cfgp), "send-test-alert", "--images", str(img)])
    assert rc == 1 and "no webhook key" in capsys.readouterr().out
