import json
import os

import cv2
import numpy as np
import pytest

from fishcam.clock import clock_synced
from fishcam.config import Config
from fishcam.pipeline import Pipeline, select_captures
from synth import make_clip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_clip(path, data_dir, **kw):
    cfg = Config(data_dir=str(data_dir), model_path=os.path.join(ROOT, "models", "yolov8n_fish_gray.onnx"), **kw)
    pipe = Pipeline(cfg, ROOT)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / cfg.process_fps)))
    events = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            ev = pipe.process(f, i / fps, wall=1798200000 + i / fps)
            if ev:
                events.append(ev)
        i += 1
    ev = pipe.finish(i / fps)
    if ev:
        events.append(ev)
    return pipe, events


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    make_clip(str(d / "nofish.mp4"))
    make_clip(str(d / "lure.mp4"), lure=True)
    make_clip(str(d / "fish.mp4"), fish=True)
    return d


def test_no_alert_on_particles_and_sway(clips, tmp_path):
    for name in ("nofish.mp4", "lure.mp4"):
        pipe, events = run_clip(str(clips / name), tmp_path / name)
        assert [e for e in events if not e["alert_suppressed_cooldown"]] == [], name


def test_motion_fallback_finds_moving_fish_shape(clips, tmp_path):
    pipe, events = run_clip(str(clips / "fish.mp4"), tmp_path / "m", detector="motion")
    assert len([e for e in events if not e["alert_suppressed_cooldown"]]) == 1


def test_neural_model_loads_and_runs():
    from fishcam.detector import NeuralDetector
    n = NeuralDetector(os.path.join(ROOT, "models", "yolov8n_fish_gray.onnx"), 0.35)
    img = np.full((480, 720, 3), 100, np.uint8)
    assert n.detect(img) == []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert n.detect(gray) == []


def test_select_captures_spread_and_sharp():
    rng = np.random.default_rng(0)
    cands = []
    for i in range(30):
        cands.append({"t": i * 0.2, "sharp": float(i % 5), "thumb": rng.normal(i * 3, 1, (48, 64)).astype(np.float32),
                      "fish_hit": True})
    picks = select_captures(cands, 3)
    assert len(picks) == 3
    ts = [p["t"] for p in picks]
    assert ts == sorted(ts)
    assert ts[-1] - ts[0] > 2.0


def test_unsynced_capture_folder_marked(clips, tmp_path, monkeypatch):
    monkeypatch.setenv("FISHCAM_CLOCK_SYNCED", "0")
    pipe, events = run_clip(str(clips / "fish.mp4"), tmp_path / "u", detector="motion")
    assert events and events[0]["clock_synced"] is False
    assert "CLOCK-UNSYNCED" in events[0]["captures_dir"]
    q = list((tmp_path / "u" / "queue").iterdir())
    meta = json.loads((q[0] / "event.json").read_text())
    assert meta["clock_synced"] is False


def test_clock_flag(monkeypatch):
    monkeypatch.setenv("FISHCAM_CLOCK_SYNCED", "1")
    assert clock_synced() is True
