"""Synthetic underwater-looking clips for tests: plain bottom, drifting particles,
camera sway, a moving lure, and a fish-shaped object (optionally paste a real crop)."""
from __future__ import annotations

import cv2
import numpy as np

W, H, FPS = 720, 480, 25


def background(seed=1):
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 3), np.uint8)
    base[:] = (90, 110, 80)
    noise = rng.integers(0, 40, (H // 8, W // 8, 3), dtype=np.uint8)
    noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    base = cv2.add(base, noise)
    for _ in range(25):
        c = tuple(int(v) for v in rng.integers(40, 200, 2))
        cv2.circle(base, c, int(rng.integers(8, 30)), tuple(int(v) for v in rng.integers(50, 140, 3)), -1)
    return cv2.GaussianBlur(base, (5, 5), 0)


def draw_fish(img, x, y, scale=1.0, color=(40, 50, 45)):
    ax = int(55 * scale)
    ay = int(18 * scale)
    cv2.ellipse(img, (int(x), int(y)), (ax, ay), 0, 0, 360, color, -1)
    pts = np.array([[x - ax, y], [x - ax - 25 * scale, y - 18 * scale], [x - ax - 25 * scale, y + 18 * scale]], np.int32)
    cv2.fillPoly(img, [pts], color)


def make_clip(path, seconds=12, fish=False, particles=True, sway=True, lure=False, gray=False, seed=1):
    rng = np.random.default_rng(seed)
    bg = background(seed)
    n = int(seconds * FPS)
    parts = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.3, 1.2), rng.uniform(0.2, 0.8)) for _ in range(60)]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H), True)
    for i in range(n):
        f = bg.copy()
        if sway:
            dx = 6 * np.sin(i / 9.0)
            dy = 4 * np.sin(i / 13.0)
            f = cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REFLECT)
        if particles:
            for (px, py, vx, vy) in parts:
                x = int((px + vx * i) % W)
                y = int((py + vy * i) % H)
                cv2.circle(f, (x, y), 2, (200, 210, 200), -1)
        if lure:
            lx = W * 0.7
            ly = H * 0.5 + 25 * np.sin(i / 4.0)
            cv2.line(f, (int(lx), 0), (int(lx), int(ly) - 12), (220, 220, 220), 1)
            cv2.ellipse(f, (int(lx), int(ly)), (6, 14), 0, 0, 360, (30, 30, 180), -1)
        if fish:
            t = i / FPS
            if 3.0 <= t <= 8.0:
                x = -80 + (t - 3.0) * 170
                y = H * 0.55 + 20 * np.sin(t * 2)
                draw_fish(f, x, y, 1.2)
        if gray:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            f = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        vw.write(f)
    vw.release()
    return path
