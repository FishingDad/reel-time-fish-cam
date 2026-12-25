import base64
import json
import os
import time

import cv2
import numpy as np
import pytest

from fishcam.alerts import AlertQueue, Sender, build_payload, build_payload_fitting
from fishcam.config import Config, load_config
from mock_webhook import Mock


def make_img(seed=0, w=854, h=480):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), 60, (20, 20, 20), -1)
    return img


def write_imgs(d, n=3):
    os.makedirs(d, exist_ok=True)
    paths = []
    for i in range(n):
        p = os.path.join(d, f"capture_{i+1}.jpg")
        cv2.imwrite(p, make_img(i))
        paths.append(p)
    return paths


def event(eid="fish-test-1", synced=True):
    e = {"event_id": eid, "captured_at": "2026-12-25T12:00:00-05:00", "duration_seconds": 4.26,
         "detector_confidence": 0.8123, "clock_synced": synced}
    return e


def test_payload_shape():
    p = build_payload(event(), [("a.jpg", b"\xff\xd8xx")], Config())
    assert set(p) == {"event_id", "captured_at", "duration_seconds", "detector_confidence", "images"}
    assert p["duration_seconds"] == 4.3
    assert p["images"][0]["mime_type"] == "image/jpeg"
    assert base64.b64decode(p["images"][0]["data_base64"]) == b"\xff\xd8xx"


def test_unsynced_clock_is_marked():
    p = build_payload(event(synced=False), [], Config())
    assert p["clock_synced"] is False and "captured_at_note" in p


def test_payload_limits_to_three_images_and_shrinks():
    cfg = Config()
    imgs = [(f"{i}.jpg", make_img(i)) for i in range(5)]
    p, size = build_payload_fitting(event(), imgs, cfg)
    assert len(p["images"]) == 3
    raw = base64.b64decode(p["images"][0]["data_base64"])
    dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape[1] == cfg.alert_image_width
    cfg.alert_max_body_bytes = 8000
    p2, size2 = build_payload_fitting(event(), imgs, cfg)
    assert size2 < size


def test_send_to_mock(tmp_path, monkeypatch):
    mock = Mock("k123").start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = Config(webhook_url=mock.url, data_dir=str(tmp_path))
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-a"), write_imgs(str(tmp_path / "src")))
        res = Sender(cfg, q).flush()
        assert res["sent"] == 1
        r = mock.requests[0]
        assert r["auth_ok"] and r["errors"] == [] and r["image_count"] == 3
        assert r["content_type"] == "application/json"
        assert q.counts() == {"queued": 0, "sent": 1, "failed": 0}
    finally:
        mock.stop()


def test_offline_then_retry_keeps_event_id(tmp_path, monkeypatch):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
    cfg = Config(webhook_url="http://127.0.0.1:9/hook", data_dir=str(tmp_path), retry_base_seconds=0.01)
    q = AlertQueue(tmp_path)
    q.enqueue(event("fish-b"), write_imgs(str(tmp_path / "src"), 2))
    s = Sender(cfg, q)
    assert s.flush()["retry"] == 1
    assert q.counts()["queued"] == 1  # survives on disk
    mock = Mock("k123").start()
    try:
        cfg.webhook_url = mock.url
        time.sleep(0.05)
        assert Sender(cfg, AlertQueue(tmp_path)).flush()["sent"] == 1
        assert mock.requests[0]["event_id"] == "fish-b"
    finally:
        mock.stop()


def test_rejected_key_goes_to_failed(tmp_path, monkeypatch):
    mock = Mock("right").start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "wrong")
        cfg = Config(webhook_url=mock.url, data_dir=str(tmp_path))
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-c"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["failed"] == 1
        assert q.counts()["failed"] == 1
    finally:
        mock.stop()


def test_dry_run_sends_nothing(tmp_path):
    mock = Mock("k").start()
    try:
        cfg = Config(webhook_url=mock.url, data_dir=str(tmp_path), dry_run=True)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-d"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["dry"] == 1
        assert mock.requests == []
        assert q.counts()["queued"] == 1
    finally:
        mock.stop()


def test_key_not_in_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "supersecretvalue")
    cfg = Config(webhook_url="http://127.0.0.1:9/hook", data_dir=str(tmp_path))
    q = AlertQueue(tmp_path)
    q.enqueue(event("fish-e"), write_imgs(str(tmp_path / "src"), 1))
    with caplog.at_level("DEBUG"):
        Sender(cfg, q).flush()
    assert "supersecretvalue" not in caplog.text
    for p in tmp_path.rglob("*.json"):
        assert "supersecretvalue" not in p.read_text()


def test_config_env_override(tmp_path, monkeypatch):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"alert_image_width": 320, "webhook_url": "https://example.invalid/hook"}))
    monkeypatch.setenv("FISHCAM_ALERT_IMAGE_COUNT", "2")
    cfg = load_config(str(p))
    assert cfg.alert_image_width == 320 and cfg.alert_image_count == 2
    assert cfg.webhook_url == "https://example.invalid/hook"
