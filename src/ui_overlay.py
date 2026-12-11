"""Utility functions for drawing HUD/UI on top of frames."""
from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np


Color = Tuple[int, int, int]
Point = Tuple[int, int]


def overlay_sprite(frame: np.ndarray, sprite: np.ndarray, center: Point, scale: float = 1.0) -> None:
    if sprite is None or sprite.size == 0:
        return

    h, w = sprite.shape[:2]
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    sprite_resized = cv2.resize(sprite, (new_w, new_h))

    x, y = center
    top_left_x = int(x - new_w / 2)
    top_left_y = int(y - new_h / 2)

    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, top_left_x)
    y1 = max(0, top_left_y)
    x2 = min(frame_w, top_left_x + new_w)
    y2 = min(frame_h, top_left_y + new_h)

    sprite_h, sprite_w = sprite_resized.shape[:2]
    sprite_x1 = max(0, x1 - top_left_x)
    sprite_y1 = max(0, y1 - top_left_y)

    overlap_w = min(x2 - x1, sprite_w - sprite_x1)
    overlap_h = min(y2 - y1, sprite_h - sprite_y1)
    if overlap_w <= 0 or overlap_h <= 0:
        return

    x2 = x1 + overlap_w
    y2 = y1 + overlap_h
    sprite_x2 = sprite_x1 + overlap_w
    sprite_y2 = sprite_y1 + overlap_h

    roi = frame[y1:y2, x1:x2]
    sprite_roi = sprite_resized[sprite_y1:sprite_y2, sprite_x1:sprite_x2]
    if sprite_roi.shape[0] == 0 or sprite_roi.shape[1] == 0:
        return

    if sprite_roi.shape[2] == 4:
        alpha = sprite_roi[..., 3:] / 255.0
        roi[:] = (1 - alpha) * roi + alpha * sprite_roi[..., :3]
    else:
        roi[:] = sprite_roi


def draw_centered_banner(frame: np.ndarray, text: str, y_ratio: float, color: Color) -> None:
    """Draw a centered semi-transparent banner with a subtle drop shadow."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.4
    thickness = 2
    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    x = (w - text_size[0]) // 2
    y = int(h * y_ratio)

    pad_x = 28
    pad_y = 18
    left = x - pad_x
    right = x + text_size[0] + pad_x
    top = y - text_size[1] - pad_y
    bottom = y + pad_y // 2

    # shadow
    cv2.rectangle(frame, (left + 6, top + 6), (right + 6, bottom + 6), (0, 0, 0), -1)

    # semi-transparent panel by blending
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), (18, 18, 30), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # border
    cv2.rectangle(frame, (left, top), (right, bottom), (60, 120, 200), 2)

    # main text
    cv2.putText(frame, text, (x, y), font, scale, color, thickness + 1, cv2.LINE_AA)


def draw_trail(frame: np.ndarray, points: Sequence[Point]) -> None:
    """Draw a sleeker, neon trail using a purple -> cyan gradient."""
    if len(points) < 2:
        return
    glow = np.zeros_like(frame)
    core = np.zeros_like(frame)
    total = len(points) - 1
    for i in range(1, len(points)):
        t = i / total
        # gradient from magenta to cyan
        color = (
            int(200 * (1 - t) + 30 * t),
            int(50 * (1 - t) + 200 * t),
            int(180 * (1 - t) + 240 * t),
        )
        thickness = int(4 + 8 * (1 - t))
        cv2.line(glow, points[i - 1], points[i], color, thickness, cv2.LINE_AA)
        cv2.line(core, points[i - 1], points[i], (255, 255, 255), max(1, thickness // 4), cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 7)
    frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.28, 0)
    frame[:] = cv2.addWeighted(frame, 1.0, core, 0.6, 0)


def draw_score_panel(frame: np.ndarray, score: int, best: int, level: int, combo: float) -> None:
    """Top-center score panel with soft background and clear metrics."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 360, 100
    left = (w - panel_w) // 2
    top = 12

    # semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (left + panel_w, top + panel_h), (12, 18, 28), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # subtle border
    cv2.rectangle(frame, (left, top), (left + panel_w, top + panel_h), (90, 160, 200), 2)

    # Score (left)
    cv2.putText(frame, f"Score: {score}", (left + 18, top + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 245), 2, cv2.LINE_AA)
    # Best (center)
    cv2.putText(frame, f"Best: {best}", (left + panel_w // 2 - 40, top + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190, 210, 230), 2, cv2.LINE_AA)
    # Combo and level (right)
    cv2.putText(frame, f"Lvl {level}", (left + 18, top + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 210, 170), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Combo {combo:.1f}x", (left + panel_w - 150, top + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (250, 200, 90), 2, cv2.LINE_AA)


def draw_lives(frame: np.ndarray, lives: int, sprite: np.ndarray) -> None:
    """Draw lives as a vertical stack of hearts on the left side."""
    if lives <= 0:
        return
    base_x = 36
    base_y = 46
    gap = 52
    for i in range(lives):
        y = base_y + i * gap
        # small shadow circle
        cv2.circle(frame, (base_x + 8, y + 6), 20, (0, 0, 0), -1)
        # heart sprite if provided, else fallback to a filled circle
        if sprite is not None and sprite.size:
            overlay_sprite(frame, sprite, (base_x, y), 0.36)
        else:
            cv2.circle(frame, (base_x, y), 18, (220, 40, 90), -1)
            cv2.circle(frame, (base_x, y), 18, (255, 255, 255), 2)


