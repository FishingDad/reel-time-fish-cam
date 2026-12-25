"""Configuration.

Settings come from (lowest to highest priority):
  built-in defaults -> JSON config file -> environment variables.

The webhook key is never written into the shipped files. Put it in the
environment variable named by webhook_key_env (default FISHCAM_WEBHOOK_KEY)
or in the local config file, which should be readable only by the user
running the service (chmod 600).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATHS = [
    "config.json",
    os.path.expanduser("~/.config/fishcam/config.json"),
    "/etc/fishcam/config.json",
]


@dataclass
class Config:
    # Input
    source: str = "auto"            # "auto", a camera index like "0", or a video file path
    process_fps: float = 5.0        # frames per second actually analysed
    proc_width: int = 480           # width used for motion analysis

    # Detector
    detector: str = "auto"          # auto | neural | motion
    model_path: str = "models/yolov8n_fish_gray.onnx"
    neural_conf: float = 0.35       # minimum confidence to call a box a fish
    neural_threads: int = 2         # ONNX Runtime threads (Pi 5 has 4 cores)
    neural_every: int = 1           # run the neural detector on every Nth candidate frame
    neural_required: bool = True    # if neural is loaded, a visit needs at least one neural hit

    # Motion gate
    motion_min_area: float = 0.0015  # fraction of frame
    motion_max_area: float = 0.45    # fraction of frame (bigger = scene change / sway)
    motion_var_threshold: float = 24.0
    global_motion_frac: float = 0.35  # if more than this fraction changed, treat as camera move
    warmup_frames: int = 10

    # Visit logic
    start_hits: int = 3             # fish frames needed to open a visit
    start_window: int = 6           # ...within this many analysed frames
    end_misses: int = 12            # analysed frames without fish before the visit ends
    min_visit_seconds: float = 0.8
    captures_per_visit: int = 3
    cooldown_seconds: float = 90.0  # after an alert, ignore new visits for this long
    cooldown_clear_seconds: float = 20.0  # ...unless nothing was seen for this long

    # Storage
    data_dir: str = "data"
    jpeg_quality_original: int = 92
    max_capture_mb: int = 4000      # delete oldest visit folders above this size
    min_free_mb: int = 500

    # Alert photos (uploaded through the image route; the webhook gets links)
    alert_image_width: int = 960
    alert_jpeg_quality: int = 82
    alert_image_count: int = 3
    alert_max_body_bytes: int = 1500   # the webhook body must stay under this

    # Image route: where photos are uploaded so the webhook can carry links
    image_route: str = "ntfy"          # ntfy
    ntfy_server: str = "https://ntfy.sh"
    ntfy_topic: str = ""               # empty = generate a random topic once, saved in data_dir/ntfy_topic
    ntfy_token_env: str = "FISHCAM_NTFY_TOKEN"
    ntfy_token: str = ""               # only for a protected or self-hosted ntfy server
    ntfy_link_lifetime_seconds: float = 10800.0  # used only if the server does not report an expiry
    link_expiry_margin_seconds: float = 900.0    # re-upload if a link expires sooner than this
    upload_timeout_seconds: float = 60.0

    # Webhook
    webhook_url: str = ""
    webhook_key_env: str = "FISHCAM_WEBHOOK_KEY"
    webhook_key: str = ""           # prefer the environment variable
    webhook_timeout_seconds: float = 30.0
    retry_base_seconds: float = 15.0
    retry_max_seconds: float = 900.0
    max_attempts: int = 200
    dry_run: bool = False

    # Phone view
    web_enabled: bool = True
    web_bind: str = "0.0.0.0"
    web_port: int = 8080
    web_user: str = "fish"
    web_password: str = ""          # empty = phone view refuses to start
    preview_fps: float = 2.0
    preview_width: int = 640

    # Clock
    clock_sync_file: str = "/run/systemd/timesync/synchronized"

    log_level: str = "INFO"

    _source_path: str = field(default="", repr=False)

    def resolved_webhook_key(self) -> str:
        env_val = os.environ.get(self.webhook_key_env, "") if self.webhook_key_env else ""
        return env_val or self.webhook_key or ""

    def resolved_ntfy_token(self) -> str:
        env_val = os.environ.get(self.ntfy_token_env, "") if self.ntfy_token_env else ""
        return env_val or self.ntfy_token or ""

    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser()


def _coerce(value: str, typ: Any) -> Any:
    t = str(typ)
    if "bool" in t:
        return value.strip().lower() in ("1", "true", "yes", "on")
    if "int" in t and "float" not in t:
        return int(value)
    if "float" in t:
        return float(value)
    return value


def find_config_file(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    env = os.environ.get("FISHCAM_CONFIG")
    if env:
        return env
    for p in DEFAULT_CONFIG_PATHS:
        if os.path.isfile(p):
            return p
    return None


def load_config(path: str | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    names = {f.name: f.type for f in fields(Config)}
    chosen = find_config_file(path)
    if chosen:
        if not os.path.isfile(chosen):
            raise FileNotFoundError(f"config file not found: {chosen}")
        with open(chosen, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for k, v in data.items():
            if k.startswith("_"):
                continue
            if k not in names:
                raise ValueError(f"unknown config key: {k}")
            setattr(cfg, k, v)
        cfg._source_path = chosen
    for k, typ in names.items():
        if k.startswith("_"):
            continue
        env_name = "FISHCAM_" + k.upper()
        if env_name in os.environ:
            setattr(cfg, k, _coerce(os.environ[env_name], typ))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
    cfg.alert_image_count = max(0, min(3, int(cfg.alert_image_count)))
    return cfg
