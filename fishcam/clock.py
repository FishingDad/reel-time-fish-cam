"""Clock helpers.

A Raspberry Pi 5 has a built-in real-time clock, but it only keeps time while
powered off if the optional RTC battery is fitted. Without it (and without
network time yet), the clock can be wrong after power-up. Captures made before
the clock is known to be right are marked as such.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess

MIN_PLAUSIBLE_YEAR = 2026


def clock_synced(sync_file: str = "/run/systemd/timesync/synchronized") -> bool:
    forced = os.environ.get("FISHCAM_CLOCK_SYNCED")
    if forced is not None:
        return forced.strip().lower() in ("1", "true", "yes")
    if dt.datetime.now().year < MIN_PLAUSIBLE_YEAR:
        return False
    if os.path.exists(sync_file):
        return True
    try:
        out = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0:
            return out.stdout.strip().lower() == "yes"
    except Exception:
        pass
    # Not Linux with systemd (e.g. Windows/Mac test run): trust the system clock
    # as long as the date is plausible.
    if os.name != "posix" or not os.path.isdir("/run/systemd"):
        return True
    return False


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            return fh.read().strip()[:8]
    except Exception:
        return "nobootid"
