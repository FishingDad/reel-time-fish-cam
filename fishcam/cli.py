"""Command line:

  python -m fishcam run [--source auto|0|file.mp4] [--dry-run] [--config config.json]
  python -m fishcam cameras                 list capture devices
  python -m fishcam preview [--source 0]    save preview.jpg from the camera
  python -m fishcam send-test-alert [--images a.jpg b.jpg c.jpg] [--small]
  python -m fishcam check-image-route [--images a.jpg]   upload one photo, download it, compare (no webhook)
  python -m fishcam flush                   try to send queued alerts now
  python -m fishcam status                  queue counts and clock state
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .alerts import AlertQueue, Sender, build_payload, new_event_id
from .clock import clock_synced, now_iso
from .config import load_config
from .pipeline import Pipeline
from .sources import Source, list_cameras
from .webstatus import SharedState, start_web

log = logging.getLogger("fishcam")
STOP = threading.Event()


def _setup_logging(level):
    logging.basicConfig(level=getattr(logging, str(level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def base_dir() -> str:
    return str(Path(__file__).resolve().parent.parent)


def cmd_run(args):
    cfg = load_config(args.config, {"source": args.source, "data_dir": args.data_dir,
                                    "detector": args.detector})
    if args.dry_run:
        cfg.dry_run = True
    if args.no_web:
        cfg.web_enabled = False
    _setup_logging(cfg.log_level)
    queue = AlertQueue(cfg.data_path())
    sender = Sender(cfg, queue)
    pipe = Pipeline(cfg, base_dir(), queue)
    state = SharedState()
    srv = start_web(cfg, state)
    log.info("detector mode: %s%s", pipe.detector.mode,
             f" (neural unavailable: {pipe.detector.neural_error})" if pipe.detector.neural_error else "")

    def stop(*_):
        STOP.set()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    src_spec = cfg.source
    backoff = 2.0
    last_flush = 0.0
    while not STOP.is_set():
        try:
            src = Source(src_spec)
        except Exception as e:
            log.error("cannot open source %s: %s; retrying in %.0fs", src_spec, e, backoff)
            state.update(state="waiting for camera", error=str(e))
            _flush(sender, last_flush)
            STOP.wait(backoff)
            backoff = min(30.0, backoff * 2)
            continue
        backoff = 2.0
        step = max(1, int(round(src.fps / max(0.1, cfg.process_fps))))
        log.info("source %s opened: %.2f fps, analysing every %d frame(s)", src.spec, src.fps, step)
        n = 0
        last_preview = 0.0
        t_start = time.monotonic()
        while not STOP.is_set():
            frame = src.read()
            if frame is None:
                break
            n += 1
            now = time.monotonic()
            if cfg.preview_fps > 0 and now - last_preview >= 1.0 / cfg.preview_fps:
                last_preview = now
                _publish_preview(state, frame, pipe, cfg)
            if (n - 1) % step != 0:
                continue
            t = src.position_seconds() if src.is_file else now - t_start
            pipe.process(frame, t)
            if now - last_flush > 10:
                last_flush = now
                sender.flush()
        src.release()
        if src.is_file:
            break
        if not STOP.is_set():
            log.warning("camera stopped delivering frames; reopening")
            state.update(state="camera lost, reopening")
            STOP.wait(2)
    t_end = time.monotonic()
    pipe.finish(t_end)
    sender.flush()
    if srv:
        srv.shutdown()
    summary = dict(pipe.stats)
    if summary["neural_runs"]:
        summary["neural_ms_avg"] = round(summary["neural_ms_total"] / summary["neural_runs"], 1)
    summary["queue"] = queue.counts()
    summary["detector_mode"] = pipe.detector.mode
    print(json.dumps(summary, indent=2))
    return 0


def _flush(sender, last):
    try:
        sender.flush()
    except Exception as e:
        log.warning("flush failed: %s", e)


def _publish_preview(state, frame, pipe, cfg):
    img = frame
    res = pipe.last_result
    if res is not None and res.boxes:
        img = frame.copy()
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in (b.x1, b.y1, b.x2, b.y2)] if hasattr(b, "x1") else [int(v) for v in b[:4]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    h, w = img.shape[:2]
    if w > cfg.preview_width:
        img = cv2.resize(img, (cfg.preview_width, int(h * cfg.preview_width / w)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if ok:
        state.set_preview(buf.tobytes())
    q = pipe.queue.counts()
    state.update(state=pipe.state, detector=pipe.detector.mode, frames_analysed=pipe.stats["frames"],
                 visits=pipe.stats["visits"], alerts_queued_total=pipe.stats["alerts"],
                 alerts_suppressed_cooldown=pipe.stats["suppressed"], queue=q,
                 clock_synced=clock_synced(cfg.clock_sync_file), time_now=now_iso(),
                 dry_run=cfg.dry_run)


def cmd_cameras(args):
    cams = list_cameras()
    if not cams:
        print("No cameras found. Is the USB capture device plugged in?")
        return 1
    for c in cams:
        print(f"index {c['index']}: {c['name'] or '(unnamed)'} {c['width']}x{c['height']}")
    return 0


def cmd_preview(args):
    cfg = load_config(args.config, {"source": args.source})
    src = Source(cfg.source)
    frame = None
    for _ in range(10):
        f = src.read()
        if f is not None:
            frame = f
    src.release()
    if frame is None:
        print("camera opened but gave no picture")
        return 1
    out = args.out or "preview.jpg"
    cv2.imwrite(out, frame)
    print(f"saved {out} ({frame.shape[1]}x{frame.shape[0]}) from source {src.spec}")
    return 0


def _sample_images():
    d = Path(base_dir()) / "samples"
    return sorted(str(p) for p in d.glob("*.jpg"))


def cmd_test_alert(args):
    """Queue one TEST- alert from chosen photos and try to send it through the normal path:
    upload photos, check each link, then post the short webhook body."""
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    if args.dry_run:
        cfg.dry_run = True
    if args.small:
        cfg.alert_image_width = min(cfg.alert_image_width, 240)
        cfg.alert_jpeg_quality = min(cfg.alert_jpeg_quality, 50)
        cfg.alert_image_count = 1
    paths = args.images or _sample_images()
    if args.small:
        paths = paths[:1]
    paths = paths[:3]
    for p in paths:
        if cv2.imread(p) is None:
            print(f"cannot read image {p}")
            return 1
    if not paths:
        print("no images to send")
        return 1
    synced = clock_synced(cfg.clock_sync_file)
    event = {"event_id": new_event_id(args.prefix), "captured_at": now_iso(),
             "duration_seconds": 0.0, "detector_confidence": 0.0, "clock_synced": synced}
    queue = AlertQueue(cfg.data_path())
    d = queue.enqueue(event, paths)
    sender = Sender(cfg, queue)
    images = sender.prepare_images(d, json.loads((d / "event.json").read_text()))
    print(f"event_id={event['event_id']} images={len(images)} "
          f"photo_bytes={[len(b) for _, b in images]}")
    if cfg.dry_run:
        preview = build_payload(event, [(n, f"https://example.invalid/file/{n}") for n, _ in images])
        out = Path(cfg.data_dir) / "dry_run_test_alert.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(preview, indent=2))
        print(f"dry-run: example payload (placeholder links) written to {out}, nothing uploaded or sent")
        return 0
    if not cfg.webhook_url:
        print(f"webhook_url is not set; event kept in queue at {d}")
        return 1
    if not cfg.resolved_webhook_key():
        print(f"no webhook key found in {cfg.webhook_key_env} or config; not sending, event kept in queue at {d}")
        return 1
    result = sender.send_dir(d)
    meta_path = {"sent": queue.sent, "failed": queue.failed}.get(result, queue.queue) / d.name / "event.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for name, up in sorted(meta.get("uploads", {}).items()):
        print(f"{name}: uploaded={bool(up.get('url'))} verified_same_bytes={up.get('verified')}")
    print(f"result={result} {sender.last_result}")
    if result == "sent":
        print(f"webhook_body_bytes={meta.get('sent_body_bytes')}")
        return 0
    if result == "retry":
        print("kept in the queue; run 'python -m fishcam flush' later to retry")
        return 2
    return 3


def cmd_check_image_route(args):
    """Upload one photo through the image route, download the link, compare bytes. No webhook call."""
    from .alerts import encode_jpeg, sha256
    from .imageroute import UploadError, download
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    paths = args.images or _sample_images()
    if not paths:
        print("no image given")
        return 1
    img = cv2.imread(paths[0])
    if img is None:
        print(f"cannot read image {paths[0]}")
        return 1
    data = encode_jpeg(img, int(cfg.alert_image_width), int(cfg.alert_jpeg_quality))
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    try:
        route = Sender(cfg, AlertQueue(cfg.data_path())).route
        res = route.upload("img1.jpg", data)
        got = download(res["url"], float(cfg.upload_timeout_seconds))
    except UploadError as e:
        print(f"check failed: {e}")
        return 2
    except Exception as e:
        print(f"check failed: {type(e).__name__}")
        return 2
    same = got == data
    print(json.dumps({
        "route": res["route"],
        "uploaded_bytes": len(data),
        "uploaded_size": f"{dec.shape[1]}x{dec.shape[0]}",
        "uploaded_sha256": sha256(data),
        "downloaded_bytes": len(got),
        "downloaded_sha256": sha256(got),
        "identical": same,
        "link": res["url"],
        "link_expires_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(res["expires"])),
        "link_valid_minutes": round((res["expires"] - time.time()) / 60.0, 1),
    }, indent=2))
    return 0 if same else 3


def cmd_flush(args):
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    q = AlertQueue(cfg.data_path())
    print(json.dumps(Sender(cfg, q).flush(force=True)))
    return 0


def cmd_status(args):
    cfg = load_config(args.config)
    q = AlertQueue(cfg.data_path())
    print(json.dumps({"queue": q.counts(), "clock_synced": clock_synced(cfg.clock_sync_file),
                      "time_now": now_iso(), "webhook_url_set": bool(cfg.webhook_url),
                      "webhook_key_set": bool(cfg.resolved_webhook_key()),
                      "config_file": cfg._source_path or None}, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fishcam", description="Fish camera spotter")
    ap.add_argument("--config", help="path to config.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="watch the camera and queue alerts")
    r.add_argument("--source", help="auto, camera index, or video file")
    r.add_argument("--data-dir", dest="data_dir")
    r.add_argument("--detector", choices=["auto", "neural", "motion"])
    r.add_argument("--dry-run", action="store_true", help="detect and save, but never POST")
    r.add_argument("--no-web", action="store_true")
    sub.add_parser("cameras", help="list capture devices")
    p = sub.add_parser("preview", help="save one frame from the camera")
    p.add_argument("--source")
    p.add_argument("--out")
    t = sub.add_parser("send-test-alert", help="send sample fish images to the webhook")
    t.add_argument("--images", nargs="+")
    t.add_argument("--small", action="store_true", help="one small image")
    t.add_argument("--prefix", default="TEST")
    t.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("check-image-route", help="upload one photo, download the link, compare bytes; no webhook")
    c.add_argument("--images", nargs="+")
    sub.add_parser("flush", help="send queued alerts now")
    sub.add_parser("status", help="show queue and clock state")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "cameras": cmd_cameras, "preview": cmd_preview,
            "send-test-alert": cmd_test_alert, "check-image-route": cmd_check_image_route,
            "flush": cmd_flush, "status": cmd_status}[args.cmd](args)
