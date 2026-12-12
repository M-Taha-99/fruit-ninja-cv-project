"""Run the webcam fruit-slicing game."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import config
from .asset_utils import AssetManager
from .game_objects import Fruit, FruitHalf, Splash, spawn_wave, sprite_scale, swept_hit
from .hand_tracker import HandLandmark, HandTracker
from .ui_overlay import (
    RoundResult, draw_cursor, draw_hud, draw_menu, draw_slice_burst, draw_slice_score,
    draw_trail, menu_layout, overlay_sprite,
)


@dataclass
class FloatingScore:
    points: int
    position: np.ndarray
    born_at: float


class FruitNinjaApp:
    def __init__(self) -> None:
        self.assets = AssetManager()
        self.rng = np.random.default_rng()
        self.best_score = 0
        self.settings = config.GameSettings()
        self._reset_state()

    def _reset_state(self) -> None:
        self.fruits: list[Fruit] = []
        self.halves: list[FruitHalf] = []
        self.splashes: list[Splash] = []
        self.popups: list[FloatingScore] = []
        self.trail: deque[tuple[np.ndarray, np.ndarray, float]] = deque()
        self.finger: np.ndarray | None = None
        self.raw_finger: np.ndarray | None = None
        self.finger_at = 0.0
        self.round_time = 0.0
        self.last_spawn_time = 0.0
        self.score = 0
        self.best_at_start = self.best_score
        self.sliced = 0
        self.combo = 1.0
        self.last_slice_time: float | None = None
        self.lives = config.STARTING_LIVES
        self.result: RoundResult | None = None
        self.paused = False
        self.target: str | None = None
        self.held_button: str | None = None
        self.target_since = 0.0
        self.palm_released = True

    @property
    def level(self) -> int:
        return 1 + self.score // config.POINTS_PER_LEVEL

    def run(self) -> None:
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        tracker = None
        try:
            if not cap.isOpened():
                raise RuntimeError("Could not open the webcam.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
            tracker = HandTracker()
            last_sample = time.perf_counter()
            cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(config.WINDOW_NAME, config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
            frame_shape = (config.CAMERA_HEIGHT, config.CAMERA_WIDTH)

            def on_mouse(event, x, y, _flags, _param):
                if event == cv2.EVENT_LBUTTONUP and (self.paused or self.result is not None):
                    action = self._menu_target(frame_shape, (x, y))
                    if action:
                        self._apply_menu_action(action)

            cv2.setMouseCallback(config.WINDOW_NAME, on_mouse)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                frame_shape = frame.shape
                landmark = tracker.locate_hand(frame)
                now = time.perf_counter()
                elapsed = now - last_sample
                last_sample = now

                self.advance(frame.shape, landmark, now, elapsed)
                self._render_scene(frame, landmark, now)
                cv2.imshow(config.WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                self._handle_key(key)
        finally:
            cap.release()
            if tracker is not None:
                tracker.close()
            cv2.destroyAllWindows()

    def _clear_input(self) -> None:
        self.finger = None
        self.raw_finger = None
        self.trail.clear()
        self.target = None

    def _set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.palm_released = False
        self.held_button = None
        self._clear_input()

    def _finish(self, reason: str) -> None:
        if self.result is None:
            self.best_score = max(self.best_score, self.score)
            self.result = RoundResult(
                self.score, self.best_score, self.sliced, reason, self.score > self.best_at_start,
            )
            self.paused = False
            self.palm_released = False
            self.held_button = None
            self._clear_input()

    def _handle_key(self, key: int) -> None:
        if self.result is not None:
            if key in (ord("a"), ord("r")):
                self._reset_state()
        elif key == ord("p"):
            self._set_paused(not self.paused)
        elif key == ord("e") and self.paused:
            self._finish("Round ended by player")

    def _hold(self, target: str | None, now: float) -> None:
        if target != self.target:
            self.target = target
            self.target_since = now

    def _dwell(self, now: float, duration: float) -> float:
        return min(1.0, (now - self.target_since) / duration) if self.target else 0.0

    def _menu_target(self, shape, point) -> str | None:
        _, _, buttons = menu_layout(shape, self.result is not None, self.settings)
        return next((button.action for button in buttons if button.contains(point)), None)

    def _apply_menu_action(self, action: str) -> None:
        if action == "resume":
            self._set_paused(False)
        elif action == "end":
            self._finish("Round ended by player")
        elif action == "restart":
            self._reset_state()
        else:
            if action == "defaults":
                self.settings = config.GameSettings()
            elif action == "bombs":
                self.settings = replace(self.settings, bombs=not self.settings.bombs)
            else:
                field = action[:-1]
                step = 1 if action.endswith("+") else -1
                self.settings = replace(self.settings, **{field: getattr(self.settings, field) + step})
            self.target = None

    def _handle_gesture(self, shape, landmark: HandLandmark | None, now: float) -> bool:
        if landmark is not None and not landmark.open_palm:
            self.palm_released = True

        if self.paused or self.result is not None:
            target = None
            if self.palm_released and landmark is not None and landmark.pointing:
                target = self._menu_target(shape, landmark.point)
            if target != self.held_button:
                self.held_button = None
            self._hold(target if self.held_button is None else None, now)
            if target is not None and self._dwell(now, config.BUTTON_HOLD) >= 1:
                self.held_button = target
                self._apply_menu_action(target)
            return True

        palm = landmark is not None and landmark.open_palm and self.palm_released
        self._hold("pause" if palm else None, now)
        if self._dwell(now, config.PALM_HOLD) >= 1:
            self._set_paused(True)
            return True
        return False

    def advance(self, shape, landmark: HandLandmark | None, now: float, elapsed: float) -> None:
        if elapsed > config.MAX_TRACKING_GAP:
            self._clear_input()
        if self._handle_gesture(shape, landmark, now):
            return

        height, width = shape[:2]
        scale = height / config.CAMERA_HEIGHT
        dt = min(elapsed, config.MAX_TRACKING_GAP)
        self.round_time += dt
        previous_positions = [fruit.position.copy() for fruit in self.fruits]
        for fruit in self.fruits:
            gravity = config.GRAVITY * scale * fruit.flight_speed**2
            fruit.position += fruit.velocity * dt
            fruit.position[1] += gravity * dt**2 / 2
            fruit.velocity[1] += gravity * dt

        segment = self._blade_segment(landmark, now, scale)
        if segment is not None:
            self._detect_slices(segment, previous_positions, scale)
        if self.result is not None:
            return

        on_screen = []
        missed = 0
        for fruit in self.fruits:
            if fruit.velocity[1] > 0 and fruit.position[1] - fruit.radius > height:
                missed += int(not fruit.is_bomb())
            else:
                on_screen.append(fruit)
        self.fruits = on_screen
        if missed:
            self.lives = max(0, self.lives - missed)
            self.combo = 1.0
            self.last_slice_time = None
            if self.lives == 0:
                self._finish("Out of lives")
                return

        if self.last_slice_time is not None and self.round_time - self.last_slice_time >= config.COMBO_WINDOW:
            self.combo = 1.0
        self.halves = [half for half in self.halves if self.round_time - half.born_at < 0.48]
        self.splashes = [splash for splash in self.splashes if self.round_time - splash.born_at < splash.duration]
        self.popups = [popup for popup in self.popups if self.round_time - popup.born_at < 0.64]
        interval = max(
            config.MIN_SPAWN_INTERVAL,
            config.INITIAL_SPAWN_INTERVAL - (self.level - 1) * config.SPAWN_ACCELERATION,
        ) * config.PACE_OPTIONS[self.settings.pace][1]
        if self.round_time - self.last_spawn_time >= interval:
            self.fruits.extend(spawn_wave(width, height, self.score, self.rng, self.settings))
            self.last_spawn_time = self.round_time

    def _blade_segment(self, landmark, now, scale):
        while self.trail and now - self.trail[0][2] >= config.TRAIL_DURATION:
            self.trail.popleft()
        if landmark is None or not landmark.pointing:
            self.finger = None
            self.raw_finger = None
            self.trail.clear()
            return None

        point = np.array(landmark.point)
        previous = self.finger
        raw_previous = self.raw_finger
        self.raw_finger = point
        elapsed = now - self.finger_at
        self.finger_at = now
        self.finger = point
        if previous is None or elapsed <= 0 or elapsed > config.MAX_TRACKING_GAP:
            return None

        movement = np.linalg.norm(point - raw_previous)
        speed = movement / elapsed
        response = float(np.interp(speed / scale, [0, config.SLICE_SPEED_THRESHOLD], [0.28, 0.96]))
        self.finger = previous + (point - previous) * response
        threshold = max(5, config.SLICE_SPEED_THRESHOLD * elapsed) * scale
        if min(movement, np.linalg.norm(self.finger - previous)) < threshold:
            return None
        self.trail.append((previous, self.finger, now))
        return previous, self.finger

    def _detect_slices(self, segment, previous_positions, scale: float) -> None:
        start, end = segment
        hits = []
        for index, (fruit, previous) in enumerate(zip(self.fruits, previous_positions)):
            sprite = self.assets.get(fruit.sprite_name)
            hit = swept_hit(start - previous, end - fruit.position,
                            self.assets.hit_mask(fruit.sprite_name), sprite_scale(fruit, sprite))
            if hit is not None:
                hits.append((hit, index))

        sliced = set()
        for hit, index in sorted(hits):
            fruit = self.fruits[index]
            sliced.add(index)
            if fruit.is_bomb():
                self.combo = 1.0
                self.last_slice_time = None
                self.lives = 0 if config.BOMB_INSTANT_FAIL else max(0, self.lives - 2)
                if self.lives == 0:
                    self._finish("Hit a bomb")
                    break
                continue
            hit_point = start + (end - start) * hit
            relative_hit = hit_point - (previous_positions[index] + (fruit.position - previous_positions[index]) * hit)
            self._slice_fruit(fruit, end - start, relative_hit, scale)
        self.fruits = [fruit for index, fruit in enumerate(self.fruits) if index not in sliced]

    def _slice_fruit(self, fruit, direction, relative_hit, scale: float) -> None:
        timestamp = self.round_time
        if self.last_slice_time is not None and timestamp - self.last_slice_time < config.COMBO_WINDOW:
            self.combo = min(config.MAX_COMBO, self.combo + 0.35)
        else:
            self.combo = 1.0
        self.last_slice_time = timestamp
        points = int(fruit.value * self.combo)
        self.score += points
        self.sliced += 1
        self.best_score = max(self.best_score, self.score)
        self.popups.append(FloatingScore(points, fruit.position.copy(), timestamp))

        sprite = self.assets.get(fruit.sprite_name)
        size_scale = sprite_scale(fruit, sprite)
        height, width = sprite.shape[:2]
        y, x = np.mgrid[:height, :width]
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        projection = (x - width / 2) * normal[0] + (y - height / 2) * normal[1]
        solid = sprite[..., 3] > 128
        low, high = np.percentile(projection[solid], [24, 76])
        cut = float(np.clip(np.dot(relative_hit, normal) / size_scale, low, high))
        distance = projection - cut
        cut_axis = direction / np.linalg.norm(direction)
        for side, keep in ((-1, distance < 0), (1, distance >= 0)):
            half = sprite.copy()
            half[~keep] = 0
            edge = keep & solid & (abs(distance) < max(3, 3 / size_scale))
            half[edge, :3] = (half[edge, :3].astype(float) * 0.38 + np.array([173, 236, 255]) * 0.62)
            x0, y0, w, h = cv2.boundingRect(half[..., 3])
            cropped = half[y0:y0+h, x0:x0+w].copy()
            offset = np.array([x0 + w/2 - width/2, y0 + h/2 - height/2]) * size_scale
            center = fruit.position + offset + normal * (side * 2 * scale)
            velocity = fruit.velocity * 0.60 + normal * (side * 190 * scale) + cut_axis * (34 * scale)
            self.halves.append(FruitHalf(cropped, center, velocity, size_scale, timestamp, side * 290))

        color = tuple(int(c) for c in np.percentile(sprite[solid, :3], 70, axis=0))
        angles = self.rng.uniform(0, 2 * np.pi, 12)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        velocities = directions * self.rng.uniform(75, 235, (12, 1)) * scale
        cut_center = fruit.position + normal * cut * size_scale
        self.splashes.append(Splash(fruit.position + relative_hit, color, velocities, timestamp,
                                    cut_center, cut_axis, fruit.radius))

    def _render_scene(self, frame, landmark: HandLandmark | None, now: float) -> None:
        scale = frame.shape[0] / config.CAMERA_HEIGHT
        for fruit in self.fruits:
            sprite = self.assets.get(fruit.sprite_name)
            overlay_sprite(frame, sprite, fruit.position, sprite_scale(fruit, sprite))
        for half in self.halves:
            age = self.round_time - half.born_at
            center = half.position + half.velocity * age + [0, config.GRAVITY * scale * age**2 / 2]
            fade = float(np.clip((0.48-age)/0.20, 0, 1))
            overlay_sprite(frame, half.sprite, center, half.scale, fade**1.4, angle=half.spin * age)
        for splash in self.splashes:
            draw_slice_burst(frame, splash, self.round_time - splash.born_at, scale)
        for popup in self.popups:
            draw_slice_score(frame, popup.points, popup.position, self.round_time - popup.born_at, scale)

        menu = self.paused or self.result is not None
        progress = self._dwell(now, config.BUTTON_HOLD) if menu else 0.0
        if menu:
            draw_menu(frame, self.result, self.target, progress, self.settings)
        else:
            draw_trail(frame, self.trail, now, config.TRAIL_DURATION)
            draw_hud(frame, self.score, self.best_score, self.level, self.combo,
                     self.lives, self._dwell(now, config.PALM_HOLD))
        if landmark is not None and landmark.pointing:
            point = self.finger if self.finger is not None else landmark.point
            active = bool(self.trail and now - self.trail[-1][2] < 0.065)
            draw_cursor(frame, point, active=active, menu=menu, progress=progress)


def main() -> None:
    FruitNinjaApp().run()


if __name__ == "__main__":
    main()
