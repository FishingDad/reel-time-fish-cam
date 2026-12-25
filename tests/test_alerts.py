import json
import os
import time

import cv2
import numpy as np
import pytest

from fishcam.alerts import AlertQueue, Sender, build_payload, encode_jpeg, payload_bytes
from fishcam.config import Config, load_config
from fishcam.imageroute import make_route
from mock_webhook import Mock, MockNtfy


def make_img(seed=0, w=1280, h=720):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), 60, (20, 20, 20), -1)
    return img


def write_imgs(d, n=3, prefix="capture"):
    os.makedirs(d, exist_ok=True)
    paths = []
    for i in range(n):
        p = os.path.join(d, f"{prefix}_{i+1}.jpg")
        cv2.imwrite(p, make_img(i))
        paths.append(p)
    return paths


def event(eid="fish-test-1", synced=True):
    return {"event_id": eid, "captured_at": "2026-12-25T12:00:00-05:00", "duration_seconds": 4.26,
            "detector_confidence": 0.8123, "clock_synced": synced}


def cfg_for(tmp_path, hook, ntfy, **kw):
    return Config(webhook_url=hook.url, data_dir=str(tmp_path), ntfy_server=ntfy.url,
                  retry_base_seconds=0.01, **kw)


def test_payload_shape_uses_links_and_neutral_names():
    links = [("img1.jpg", "https://ntfy.sh/file/AbCdEfGhIj.jpg"), ("img2.jpg", "https://ntfy.sh/file/KlMnOpQrSt.jpg")]
    p = build_payload(event(), links)
    assert set(p) == {"event_id", "captured_at", "duration_seconds", "detector_confidence", "images"}
    assert p["duration_seconds"] == 4.3
    assert p["images"][0] == {"filename": "img1.jpg", "mime_type": "image/jpeg",
                              "url": "https://ntfy.sh/file/AbCdEfGhIj.jpg"}
    assert "data_base64" not in payload_bytes(p).decode()


def test_payload_limits_to_three_images_and_is_short():
    links = [(f"img{i}.jpg", f"https://ntfy.sh/file/AbCdEfGhI{i}.jpg") for i in range(1, 6)]
    p = build_payload(event("fish-20261225-120000-abcdef12"), links)
    assert len(p["images"]) == 3
    assert len(payload_bytes(p)) < 1500


def test_unsynced_clock_is_marked():
    p = build_payload(event(synced=False), [])
    assert p["clock_synced"] is False and "captured_at_note" in p


def test_alert_images_are_960_wide_and_have_no_exif(tmp_path):
    from PIL import Image
    src = tmp_path / "with_exif.jpg"
    im = Image.fromarray(make_img(3, 1600, 900)[:, :, ::-1])
    exif = Image.Exif()
    exif[0x010F] = "TestMake"
    exif[0x8825] = {1: "N", 2: (42.0, 0.0, 0.0)}
    im.save(src, exif=exif)
    assert b"TestMake" in src.read_bytes()
    cfg = Config(data_dir=str(tmp_path))
    q = AlertQueue(tmp_path)
    d = q.enqueue(event("fish-x"), [str(src)])
    imgs = Sender(cfg, q).prepare_images(d, json.loads((d / "event.json").read_text()))
    assert [n for n, _ in imgs] == ["img1.jpg"]
    data = imgs[0][1]
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape[1] == 960
    assert b"TestMake" not in data and b"Exif" not in data


def test_small_images_are_not_upscaled():
    data = encode_jpeg(make_img(0, 640, 480), 960, 82)
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape[1] == 640


def test_send_uploads_verifies_then_posts_links(tmp_path, monkeypatch):
    hook, ntfy = Mock("k123").start(), MockNtfy().start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = cfg_for(tmp_path, hook, ntfy)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-a"), write_imgs(str(tmp_path / "src"), prefix="source"))
        res = Sender(cfg, q).flush()
        assert res["sent"] == 1
        r = hook.requests[0]
        assert r["auth_ok"] and r["errors"] == [] and r["image_count"] == 3
        assert r["content_type"] == "application/json"
        assert r["body_bytes"] < 1500
        assert r["filenames"] == ["img1.jpg", "img2.jpg", "img3.jpg"]
        assert len(ntfy.uploads) == 3 and len(ntfy.downloads) == 3
        assert all(u["filename"] in ("img1.jpg", "img2.jpg", "img3.jpg") for u in ntfy.uploads)
        # one random topic, reused, stored privately
        topics = {u["topic"] for u in ntfy.uploads}
        assert len(topics) == 1 and len(topics.pop()) >= 30
        assert oct((tmp_path / "ntfy_topic").stat().st_mode & 0o777) == "0o600"
        # links point at the uploaded bytes
        for url, up in zip(r["urls"], ntfy.uploads):
            assert url.endswith(up["id"] + ".jpg")
        assert q.counts() == {"queued": 0, "sent": 1, "failed": 0}
        sent_meta = json.loads((tmp_path / "sent" / "fish-a" / "event.json").read_text())
        assert all(u["verified"] for u in sent_meta["uploads"].values())
    finally:
        hook.stop()
        ntfy.stop()


def test_upload_failure_keeps_event_and_sends_no_webhook(tmp_path, monkeypatch):
    hook, ntfy = Mock("k123").start(), MockNtfy(fail_uploads=1).start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = cfg_for(tmp_path, hook, ntfy)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-b"), write_imgs(str(tmp_path / "src"), 2))
        assert Sender(cfg, q).flush()["retry"] == 1
        assert hook.requests == []
        assert q.counts()["queued"] == 1
        time.sleep(0.05)
        assert Sender(cfg, AlertQueue(tmp_path)).flush()["sent"] == 1
        assert hook.requests[0]["event_id"] == "fish-b"
        assert hook.requests[0]["image_count"] == 2
    finally:
        hook.stop()
        ntfy.stop()


def test_download_mismatch_blocks_webhook(tmp_path, monkeypatch):
    hook, ntfy = Mock("k123").start(), MockNtfy(corrupt_download=True).start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = cfg_for(tmp_path, hook, ntfy)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-m"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["retry"] == 1
        assert hook.requests == []
        meta = json.loads((tmp_path / "queue" / "fish-m" / "event.json").read_text())
        assert meta["uploads"]["img1.jpg"]["verified"] is False
    finally:
        hook.stop()
        ntfy.stop()


def test_webhook_failure_then_retry_reuses_live_links(tmp_path, monkeypatch):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
    ntfy = MockNtfy().start()
    cfg = Config(webhook_url="http://127.0.0.1:9/hook", data_dir=str(tmp_path), ntfy_server=ntfy.url,
                 retry_base_seconds=0.01)
    q = AlertQueue(tmp_path)
    q.enqueue(event("fish-w"), write_imgs(str(tmp_path / "src"), 2))
    hook = None
    try:
        assert Sender(cfg, q).flush()["retry"] == 1
        assert len(ntfy.uploads) == 2
        hook = Mock("k123").start()
        cfg.webhook_url = hook.url
        time.sleep(0.05)
        assert Sender(cfg, AlertQueue(tmp_path)).flush()["sent"] == 1
        assert len(ntfy.uploads) == 2  # not uploaded again
        assert hook.requests[0]["event_id"] == "fish-w"
    finally:
        ntfy.stop()
        if hook:
            hook.stop()


def test_expired_queued_link_is_reuploaded(tmp_path, monkeypatch):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
    ntfy = MockNtfy().start()
    cfg = Config(webhook_url="http://127.0.0.1:9/hook", data_dir=str(tmp_path), ntfy_server=ntfy.url,
                 retry_base_seconds=0.01)
    q = AlertQueue(tmp_path)
    q.enqueue(event("fish-e"), write_imgs(str(tmp_path / "src"), 2))
    hook = None
    try:
        assert Sender(cfg, q).flush()["retry"] == 1
        meta_path = tmp_path / "queue" / "fish-e" / "event.json"
        meta = json.loads(meta_path.read_text())
        old_urls = {u["url"] for u in meta["uploads"].values()}
        for u in meta["uploads"].values():
            u["expires"] = time.time() - 10  # links expired while queued
        meta["next_attempt"] = 0
        meta_path.write_text(json.dumps(meta))
        ntfy.expire_all()
        hook = Mock("k123").start()
        cfg.webhook_url = hook.url
        assert Sender(cfg, AlertQueue(tmp_path)).flush()["sent"] == 1
        assert len(ntfy.uploads) == 4
        new_urls = set(hook.requests[0]["urls"])
        assert new_urls and not (new_urls & old_urls)
    finally:
        ntfy.stop()
        if hook:
            hook.stop()


def test_link_close_to_expiry_is_reuploaded(tmp_path, monkeypatch):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
    hook, ntfy = Mock("k123").start(), MockNtfy(lifetime=60).start()  # expires in 1 min, margin is 15 min
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = cfg_for(tmp_path, hook, ntfy)
        cfg.webhook_url = "http://127.0.0.1:9/hook"
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-s"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["retry"] == 1
        cfg.webhook_url = hook.url
        time.sleep(0.05)
        assert Sender(cfg, q).flush()["sent"] == 1
        assert len(ntfy.uploads) == 2
    finally:
        hook.stop()
        ntfy.stop()


def test_oversized_body_is_not_sent(tmp_path, monkeypatch):
    hook, ntfy = Mock("k123").start(), MockNtfy().start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "k123")
        cfg = cfg_for(tmp_path, hook, ntfy, alert_max_body_bytes=100)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-big"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["failed"] == 1
        assert hook.requests == []
    finally:
        hook.stop()
        ntfy.stop()


def test_rejected_key_goes_to_failed(tmp_path, monkeypatch):
    hook, ntfy = Mock("right").start(), MockNtfy().start()
    try:
        monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "wrong")
        cfg = cfg_for(tmp_path, hook, ntfy)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-c"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["failed"] == 1
        assert q.counts()["failed"] == 1
    finally:
        hook.stop()
        ntfy.stop()


def test_dry_run_uploads_and_sends_nothing(tmp_path):
    hook, ntfy = Mock("k").start(), MockNtfy().start()
    try:
        cfg = cfg_for(tmp_path, hook, ntfy, dry_run=True)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-d"), write_imgs(str(tmp_path / "src"), 1))
        assert Sender(cfg, q).flush()["dry"] == 1
        assert hook.requests == [] and ntfy.uploads == []
        assert q.counts()["queued"] == 1
    finally:
        hook.stop()
        ntfy.stop()


def test_key_not_in_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FISHCAM_WEBHOOK_KEY", "supersecretvalue")
    ntfy = MockNtfy().start()
    try:
        cfg = Config(webhook_url="http://127.0.0.1:9/hook", data_dir=str(tmp_path), ntfy_server=ntfy.url)
        q = AlertQueue(tmp_path)
        q.enqueue(event("fish-k"), write_imgs(str(tmp_path / "src"), 1))
        with caplog.at_level("DEBUG"):
            Sender(cfg, q).flush()
        assert "supersecretvalue" not in caplog.text
        for p in tmp_path.rglob("*.json"):
            assert "supersecretvalue" not in p.read_text()
    finally:
        ntfy.stop()


def test_unknown_route_rejected():
    from fishcam.imageroute import UploadError
    with pytest.raises(UploadError):
        make_route(Config(image_route="carrier-pigeon"))


def test_plain_http_server_rejected_unless_local():
    from fishcam.imageroute import UploadError
    with pytest.raises(UploadError):
        make_route(Config(ntfy_server="http://ntfy.example.invalid"))


def test_config_env_override(tmp_path, monkeypatch):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"alert_image_width": 800, "webhook_url": "https://example.invalid/hook"}))
    monkeypatch.setenv("FISHCAM_ALERT_IMAGE_COUNT", "2")
    cfg = load_config(str(p))
    assert cfg.alert_image_width == 800 and cfg.alert_image_count == 2
    assert cfg.webhook_url == "https://example.invalid/hook"
    assert Config().alert_image_width == 960 and Config().image_route == "ntfy"
