"""OpenCV drawing helpers for the blade, HUD, and round menus."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .config import FLIGHT_OPTIONS, MAX_FRUIT_PER_WAVE, PACE_OPTIONS, STARTING_LIVES, GameSettings
from .game_objects import Splash


FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (247, 247, 243)
MUTED = (195, 187, 179)
ACCENT = (191, 244, 122)
PANEL = (39, 30, 23)
BORDER = (86, 69, 51)
SHADOW = (19, 14, 10)
WARM = (133, 200, 255)


def overlay_sprite(frame, sprite, center, scale, opacity=1.0, angle=0.0) -> None:
    base_height, base_width = np.maximum(1, np.rint(np.array(sprite.shape[:2]) * scale)).astype(int)
    width, height = base_width, base_height
    transform = None
    if angle:
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        new_width, new_height = np.ceil(np.abs(transform[:, :2]) @ [width, height]).astype(int)
        transform[:, 2] += [(new_width - width) / 2, (new_height - height) / 2]
        width, height = new_width, new_height
    x, y = np.rint(np.asarray(center) - [width / 2, height / 2]).astype(int)
    left, top = max(0, x), max(0, y)
    right, bottom = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if left >= right or top >= bottom:
        return
    # Transform premultiplied colors so transparent edges retain their color.
    blue, green, red, alpha = cv2.split(sprite)
    channels = [cv2.multiply(channel, alpha, scale=1/255) for channel in (blue, green, red)]
    rgba = cv2.merge((*channels, alpha))
    resized = cv2.resize(rgba, (base_width, base_height),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if transform is not None:
        resized = cv2.warpAffine(resized, transform, (width, height))
    visible = resized[top-y:bottom-y, left-x:right-x]
    roi = frame[top:bottom, left:right]
    rgb, alpha = visible[..., :3], visible[..., 3]
    if opacity != 1:
        rgb = cv2.convertScaleAbs(rgb, alpha=opacity)
        alpha = cv2.convertScaleAbs(alpha, alpha=opacity)
    _blend_premultiplied(roi, rgb, alpha)


def _blend_premultiplied(roi, rgb, alpha) -> None:
    inverse = cv2.bitwise_not(alpha)
    background = cv2.multiply(roi, cv2.merge((inverse, inverse, inverse)), scale=1/255)
    cv2.add(background, rgb, dst=roi)


def _blend_color(roi, mask, color, strength) -> None:
    alpha = cv2.convertScaleAbs(mask, alpha=strength)
    rgb = cv2.merge(tuple(cv2.convertScaleAbs(alpha, alpha=c/255) for c in color))
    _blend_premultiplied(roi, rgb, alpha)


def draw_trail(frame, segments, timestamp, duration) -> None:
    scale = frame.shape[0] / 720
    for start, end, born_at in segments:
        strength = max(0, 1 - (timestamp - born_at) / duration)
        if strength == 0:
            continue
        draw_blade_streak(frame, start, end, strength, scale)


def draw_blade_streak(frame, start, end, strength, scale) -> None:
    """Blend a tapered blade segment over only the affected pixels."""
    delta = end - start
    length = np.linalg.norm(delta)
    if length < 1 or strength <= 0:
        return
    normal = np.array([-delta[1], delta[0]]) / length
    pad = max(4, round(15 * scale))
    left, top = np.maximum(0, np.floor(np.minimum(start, end)).astype(int) - pad)
    right, bottom = np.minimum(frame.shape[1::-1], np.ceil(np.maximum(start, end)).astype(int) + pad + 1)
    if left >= right or top >= bottom:
        return
    roi = frame[top:bottom, left:right]
    glow = np.zeros(roi.shape[:2], np.uint8)
    origin = np.array([left, top])
    a, b = (tuple(np.rint(p - origin).astype(int)) for p in (start, end))
    width = max(1.0, (2 + 5 * strength) * scale)
    cv2.line(glow, a, b, 255, max(1, round(width * 2)), cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), max(0.7, 3 * scale))
    body = np.zeros_like(glow)
    shoulder = end - delta * 0.22
    vertices = [start + normal*width*0.32, shoulder + normal*width*0.63, end,
                shoulder - normal*width*0.63, start - normal*width*0.32]
    cv2.fillConvexPoly(body, np.rint(np.asarray(vertices) - origin).astype(np.int32), 255, cv2.LINE_AA)
    core = np.zeros_like(glow)
    cv2.line(core, a, b, 255, max(1, round(1.6 * scale)), cv2.LINE_AA)
    for mask, color, alpha in ((glow, ACCENT, 0.36), (body, ACCENT, 0.81), (core, INK, 0.96)):
        _blend_color(roi, mask, color, strength * alpha)


def draw_cursor(frame, point, *, active=False, menu=False, progress=0.0) -> None:
    scale = frame.shape[0] / 720
    center = tuple(np.rint(point).astype(int))
    radius = max(5, round((12 if menu else 9) * scale))
    stroke = max(1, round(1.5 * scale))
    color = ACCENT if active or progress else INK
    if menu:
        cv2.circle(frame, center, radius, SHADOW, stroke + 2, cv2.LINE_AA)
        cv2.circle(frame, center, radius, color, stroke, cv2.LINE_AA)
        if progress > 0:
            ring = radius + stroke + 3
            cv2.ellipse(frame, center, (ring, ring), -90, 0, 360 * progress, ACCENT, stroke + 1, cv2.LINE_AA)
    else:
        for degrees in (45, 135, 225, 315):
            arc = ((radius, radius), degrees, -24, 24)
            cv2.ellipse(frame, center, *arc, SHADOW, stroke + 2, cv2.LINE_AA)
            cv2.ellipse(frame, center, *arc, color, stroke, cv2.LINE_AA)
    cv2.circle(frame, center, stroke + 1, SHADOW, -1, cv2.LINE_AA)
    cv2.circle(frame, center, stroke, color, -1, cv2.LINE_AA)


def draw_slice_burst(frame, splash: Splash, age: float, scale: float) -> None:
    strength = 1 - age / splash.duration
    if strength <= 0:
        return
    flash = max(0, 1 - age / 0.16)
    if flash:
        reach = splash.cut_axis * splash.cut_radius * (0.94 + 0.28 * (1 - flash))
        draw_blade_streak(frame, splash.cut_center - reach, splash.cut_center + reach, flash**1.5, scale)

    positions = splash.position + splash.velocities * age + [0, 280*scale*age**2]
    tail_length = min(age, 0.024) * strength
    tails = positions - splash.velocities * tail_length
    pad = max(3, round(8 * scale))
    points = np.concatenate((positions, tails))
    left, top = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - pad)
    right, bottom = np.minimum(frame.shape[1::-1], np.ceil(points.max(axis=0)).astype(int) + pad + 1)
    if left >= right or top >= bottom:
        return
    roi = frame[top:bottom, left:right]
    particles = roi.copy()
    start_points = np.rint(tails - [left, top]).astype(int)
    end_points = np.rint(positions - [left, top]).astype(int)
    tint = tuple(int(c*0.74 + 255*0.26) for c in splash.color)
    for i, (start, end) in enumerate(zip(start_points, end_points)):
        radius = max(1, round((2.4 + i % 3) * scale * (0.4 + 0.6 * strength)))
        cv2.line(particles, tuple(start), tuple(end), tint, radius, cv2.LINE_AA)
        cv2.circle(particles, tuple(end), radius, tint, -1, cv2.LINE_AA)
        if i % 3 == 0 and radius > 1:
            cv2.circle(particles, tuple(end), 1, INK, -1, cv2.LINE_AA)
    cv2.addWeighted(particles, strength, roi, 1-strength, 0, dst=roi)


def draw_slice_score(frame, points: int, position, age: float, scale: float) -> None:
    opacity = float(np.clip((0.64-age)/0.30, 0, 1))
    if not opacity:
        return
    text = f"+{points}"
    size = scale * (0.8 + 0.24 * max(0, 1 - age / 0.17))
    thickness = max(1, round(2 * scale))
    (width, height), baseline = cv2.getTextSize(text, FONT, size, thickness)
    pad = thickness + 3
    box_width = width + 2 * pad
    box_height = height + baseline + 2 * pad
    if box_width >= frame.shape[1] or box_height >= frame.shape[0]:
        return
    x = int(np.clip(position[0] - box_width/2, 0, frame.shape[1]-box_width))
    y = int(np.clip(position[1] - (31 + 66 * age) * scale - height, 0, frame.shape[0]-box_height))
    roi = frame[y:y+box_height, x:x+box_width]
    stamp = roi.copy()
    origin = (pad, pad + height)
    cv2.putText(stamp, text, origin, FONT, size, SHADOW, thickness+3, cv2.LINE_AA)
    cv2.putText(stamp, text, origin, FONT, size, WARM, thickness, cv2.LINE_AA)
    cv2.addWeighted(stamp, opacity, roi, 1-opacity, 0, dst=roi)


def _center_text(frame, text, x, baseline, scale, width, color=INK, thickness=1) -> None:
    measured = cv2.getTextSize(text, FONT, scale, thickness)[0][0]
    if measured > width:
        scale *= width / measured
    thickness = min(thickness, max(1, round(scale * 2)))
    measured = cv2.getTextSize(text, FONT, scale, thickness)[0][0]
    cv2.putText(frame, text, (int(x-measured/2), int(baseline)), FONT, scale, color, thickness, cv2.LINE_AA)


@lru_cache(maxsize=48)
def _rounded_mask(width, height, radius):
    radius = min(radius, width // 2, height // 2)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (width-radius-1, height-1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width-1, height-radius-1), 255, -1)
    for x in (radius, width-radius-1):
        for y in (radius, height-radius-1):
            cv2.circle(mask, (x, y), radius, 255, -1, cv2.LINE_AA)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask, cv2.subtract(mask, inner)


def _panel(frame, bounds, opacity=0.93, *, radius=14, fill=PANEL, border=BORDER) -> None:
    x1, y1, x2, y2 = bounds
    if x1 >= x2 or y1 >= y2:
        return
    roi = frame[y1:y2, x1:x2]
    mask, edge = _rounded_mask(x2-x1, y2-y1, radius)
    _blend_color(roi, mask, fill, opacity)
    _blend_color(roi, edge, border, 0.8)


def draw_hud(frame, score, best, level, combo, lives, palm_progress) -> None:
    height, width = frame.shape[:2]
    scale = min(height / 720, width / 640)
    panel_width = min(width - 12, int(546 * scale))
    left = (width - panel_width) // 2
    top = max(7, int(14 * scale))
    bottom = top + int(70 * scale)
    _panel(frame, (left, top, left + panel_width, bottom), radius=max(4, round(15 * scale)))
    metrics = [("SCORE", score), ("BEST", best), ("LEVEL", level), ("COMBO", f"{combo:.1f}x"), ("LIVES", lives)]
    cell = panel_width / 5.5
    score_width = 1.5 * cell
    for i, (label, value) in enumerate(metrics):
        is_score = i == 0
        segment = score_width if is_score else cell
        edge = left if is_score else left + score_width + (i - 1) * cell
        x = edge + segment / 2
        if not is_score:
            mark = int(edge)
            cv2.line(frame, (mark, top + int(15*scale)), (mark, bottom-int(15*scale)), BORDER, 1, cv2.LINE_AA)
        color = ACCENT if is_score or (i == 3 and combo > 1) else (WARM if i == 4 and lives <= 3 else INK)
        _center_text(frame, label, x, top + 22 * scale, 0.45 * scale, segment - 8, MUTED)
        _center_text(frame, str(value), x, top + 54 * scale, (1.17 if is_score else 0.89)*scale,
                     segment - 12, color, 2)
        if i == 4:
            half = int(segment * 0.29)
            y = bottom - max(3, round(7*scale))
            start = round(x) - half
            cv2.line(frame, (start, y), (start+2*half, y), BORDER, 2, cv2.LINE_AA)
            if lives:
                length = round(2*half*min(1, lives / STARTING_LIVES))
                cv2.line(frame, (start, y), (start+length, y), WARM if lives <= 3 else ACCENT, 2, cv2.LINE_AA)
    hint_width = min(panel_width, int(240 * scale))
    hint_left = (width - hint_width) // 2
    hint_top = bottom + max(4, int(7*scale))
    hint_bottom = hint_top + int(26 * scale)
    _panel(frame, (hint_left, hint_top, hint_left + hint_width, hint_bottom), radius=max(4, round(12 * scale)))
    _center_text(frame, "Hold open palm to pause", width / 2, hint_top + 17*scale, 0.47*scale, hint_width-12, INK)
    if palm_progress:
        start = hint_left + max(5, round(11 * scale))
        stop = hint_left + hint_width - (start - hint_left)
        cv2.line(frame, (start, hint_bottom-3),
                 (start+round((stop-start)*palm_progress), hint_bottom-3), ACCENT, 2, cv2.LINE_AA)


@dataclass(frozen=True)
class RoundResult:
    score: int
    best: int
    sliced: int
    reason: str
    new_best: bool


@dataclass(frozen=True)
class MenuButton:
    action: str
    label: str
    bounds: tuple[int, int, int, int]
    enabled: bool = True

    def contains(self, point) -> bool:
        x, y = point
        x1, y1, x2, y2 = self.bounds
        return self.enabled and x1 <= x < x2 and y1 <= y < y2


def _settings_rows(settings: GameSettings):
    return [
        ("pace", "Throw pace", PACE_OPTIONS[settings.pace][0], settings.pace, len(PACE_OPTIONS) - 1),
        ("fruit_count", "Fruit per wave", str(settings.fruit_count), settings.fruit_count - 1, MAX_FRUIT_PER_WAVE - 1),
        ("flight_speed", "Flight speed", FLIGHT_OPTIONS[settings.flight_speed][0],
         settings.flight_speed, len(FLIGHT_OPTIONS) - 1),
    ]


def menu_layout(shape, results, settings=GameSettings()):
    height, width = shape[:2]
    scale = min(1.4, height / 720, width / 620)
    panel_width = int((500 if results else 552) * scale)
    panel_height = int((398 if results else 488) * scale)
    x, y = (width - panel_width) // 2, (height - panel_height) // 2
    bounds = (x, y, x + panel_width, y + panel_height)

    def button(action, label, left, top, right, bottom, enabled=True):
        return MenuButton(action, label, (x+int(left*scale), y+int(top*scale),
                                         x+int(right*scale), y+int(bottom*scale)), enabled)

    if results:
        buttons = [button("restart", "Play Again", 105, 297, 395, 349)]
    else:
        buttons = [
            button("resume", "Resume", 36, 389, 265, 441),
            button("end", "End Round", 287, 389, 516, 441),
            button("defaults", "Restore Defaults", 35, 328, 234, 369, settings != GameSettings()),
            button("bombs", "On" if settings.bombs else "Off", 309, 268, 489, 309),
        ]
        for i, (name, _, _, value, maximum) in enumerate(_settings_rows(settings)):
            top = 103 + i * 55
            buttons.append(button(f"{name}-", "-", 278, top, 329, top + 41, value > 0))
            buttons.append(button(f"{name}+", "+", 470, top, 521, top + 41, value < maximum))
    return bounds, scale, buttons


def draw_menu(frame, result: RoundResult | None, selected: str | None, progress: float,
              settings=GameSettings()) -> None:
    bounds, scale, buttons = menu_layout(frame.shape, result is not None, settings)
    x1, y1, x2, _ = bounds
    width = x2 - x1
    center = (x1 + x2) / 2
    cv2.convertScaleAbs(frame, frame, alpha=0.46)
    _panel(frame, bounds, 0.97, radius=max(6, round(23*scale)))
    if result is not None:
        _center_text(frame, result.reason, center, y1+75*scale, 0.64*scale, width-20, MUTED)
        _center_text(frame, "ROUND RESULTS", center, y1+43*scale, 0.78*scale, width-20, INK, 2)
        _center_text(frame, "NEW BEST" if result.new_best else "FINAL SCORE", center,
                     y1+126*scale, 0.56*scale, width-20, ACCENT)
        _center_text(frame, str(result.score), center, y1+209*scale, 2.95*scale, width-28, ACCENT, 3)
        _center_text(frame, f"Best  {result.best}", x1+width/4, y1+260*scale, 0.66*scale, width/2-16, MUTED)
        _center_text(frame, f"Fruit sliced  {result.sliced}", x1+width*3/4,
                     y1+260*scale, 0.66*scale, width/2-16, MUTED)
        _center_text(frame, "Point and hold or press A / R", center, y1+377*scale, 0.5*scale, width-16, MUTED)
    else:
        _center_text(frame, "PAUSED", center, y1+54*scale, 1.17*scale, width-20, INK, 2)
        _center_text(frame, "Click or point and hold", center, y1+82*scale, 0.56*scale, width-20, MUTED)
        rows = [(label, value) for _, label, value, _, _ in _settings_rows(settings)] + [("Bombs", "")]
        for i, (label, value) in enumerate(rows):
            top = 103 + i * 55
            baseline = int(y1+(top+27)*scale)
            cv2.putText(frame, label, (x1+int(37*scale), baseline), FONT, 0.65*scale, INK, 1, cv2.LINE_AA)
            _center_text(frame, value, x1+400*scale, baseline, 0.66*scale, 128*scale, ACCENT)
            divider = y1+int((top+47)*scale)
            cv2.line(frame, (x1+int(32*scale), divider), (x2-int(32*scale), divider), BORDER, 1, cv2.LINE_AA)
        _center_text(frame, "Applies to new throws", x1+385*scale, y1+354*scale, 0.5*scale, 252*scale, MUTED)
        _center_text(frame, "P to resume   E to end round", center, y1+468*scale, 0.5*scale, width-16, MUTED)
    for button in buttons:
        left, top, right, bottom = button.bounds
        active = button.action == selected
        primary = button.action in ("resume", "restart")
        fill = (80, 101, 50) if active else ((65, 87, 45) if primary else (52, 42, 34))
        if not button.enabled:
            fill = PANEL
        _panel(frame, button.bounds, 1, radius=max(4, round(9*scale)), fill=fill,
               border=ACCENT if active else BORDER)
        if active and progress:
            start = left + max(4, round(7 * scale))
            end = right - (start - left)
            cv2.line(frame, (start, bottom-3), (start+round((end-start)*progress), bottom-3), ACCENT, 2, cv2.LINE_AA)
        _center_text(frame, button.label, (left+right)/2, (top+bottom)/2+6*scale,
                     0.7*scale, right-left-12, (ACCENT if primary else INK) if button.enabled else BORDER, 2)
