from __future__ import annotations

import unittest

import numpy as np

from src import config
from src.game_objects import Fruit
from src.hand_tracker import HandLandmark
from src.main import FruitNinjaApp
from src.ui_overlay import menu_layout


SHAPE = (720, 1280, 3)


def object_at(sprite, x, y, vx=0, vy=0):
    return Fruit(
        "bomb" if sprite == "bomb.png" else "fruit",
        np.array([x, y], dtype=float), np.array([vx, vy], dtype=float), 52, sprite, 10,
    )


def finger(x, y):
    return HandLandmark((x, y), open_palm=False, pointing=True)


def button_point(action, results=False, settings=config.GameSettings()):
    _, _, buttons = menu_layout(SHAPE, results, settings)
    x1, y1, x2, y2 = next(button.bounds for button in buttons if button.action == action)
    return finger((x1+x2)/2, (y1+y2)/2)


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.app = FruitNinjaApp()
        self.time = 0.0

    def frame(self, landmark=None, elapsed=0.04):
        self.time += elapsed
        self.app.advance(SHAPE, landmark, self.time, elapsed)

    def hold(self, landmark, seconds):
        for _ in range(round(seconds / 0.04) + 1):
            self.frame(landmark)

    def test_moving_fruit_is_cut_once(self):
        self.app.fruits.append(object_at("banana.png", 440, 320, vx=-4000))
        self.frame(finger(100, 320))
        self.frame(finger(360, 320))
        self.assertEqual(self.app.score, 10)
        self.assertEqual(self.app.sliced, 1)
        self.assertEqual(len(self.app.halves), 2)
        self.assertFalse(self.app.fruits)
        self.frame(finger(150, 320))
        self.assertEqual(self.app.score, 10)

    def test_trail_cannot_score_after_the_swipe(self):
        self.frame(finger(100, 320))
        self.frame(finger(720, 320))
        self.app.fruits.extend([object_at("apple.png", 270, 320), object_at("apple.png", 700, 320)])
        self.frame(finger(720, 320))
        self.assertEqual(self.app.score, 0)
        self.assertTrue(self.app.trail)

    def test_tracking_loss_and_stall_do_not_bridge(self):
        for drop in (True, False):
            with self.subTest(drop=drop):
                self.app._reset_state()
                self.app.fruits.append(object_at("apple.png", 270, 320))
                self.frame(finger(100, 320))
                if drop:
                    self.frame()
                self.frame(finger(420, 320), elapsed=0.04 if drop else 0.25)
                self.assertEqual(self.app.score, 0)
                self.assertFalse(self.app.trail)

    def test_bomb_stops_later_hits_and_snapshots_results(self):
        self.app.fruits = [
            object_at("apple.png", 475, 320),
            object_at("bomb.png", 350, 310),
            object_at("orange.png", 215, 320),
        ]
        self.frame(finger(110, 320))
        self.frame(finger(570, 320))
        result = self.app.result
        self.assertIsNotNone(result)
        self.assertEqual((result.score, result.sliced, result.reason), (10, 1, "Hit a bomb"))
        self.assertTrue(result.new_best)
        self.hold(button_point("restart", results=True), config.BUTTON_HOLD)
        self.assertIsNone(self.app.result)
        self.assertEqual((self.app.score, self.app.sliced, self.app.best_score), (0, 0, 10))

    def test_paused_round_freezes_and_end_button_records_result(self):
        self.app.score = 12
        self.app.fruits.append(object_at("apple.png", 600, 300))
        self.hold(HandLandmark((600, 300), open_palm=True, pointing=False), config.PALM_HOLD)
        self.assertTrue(self.app.paused)
        frozen_at = self.app.round_time
        frozen_position = self.app.fruits[0].position.copy()
        self.hold(button_point("resume"), 0.3)
        self.frame()
        self.hold(button_point("resume"), 0.48)
        self.assertTrue(self.app.paused)
        self.assertEqual(self.app.round_time, frozen_at)
        np.testing.assert_array_equal(self.app.fruits[0].position, frozen_position)
        for _ in range(12):
            self.frame(button_point("resume"))
            if not self.app.paused:
                break
        self.assertFalse(self.app.paused)
        self.assertEqual(self.app.round_time, frozen_at)
        self.assertEqual(len(self.app.fruits), 1)
        self.app._handle_key(ord("p"))
        self.hold(button_point("end"), config.BUTTON_HOLD)
        self.assertEqual(self.app.result.reason, "Round ended by player")
        self.assertEqual(self.app.result.score, 12)

    def test_out_of_lives_preserves_session_best(self):
        self.app.best_score = 55
        self.app._reset_state()
        self.app.lives = 1
        self.app.fruits.append(object_at("apple.png", 300, 800, vy=100))
        self.frame()
        self.assertEqual(self.app.result.reason, "Out of lives")
        self.assertEqual(self.app.result.best, 55)
        self.assertFalse(self.app.result.new_best)

    def test_first_throw_and_long_pause_do_not_burst(self):
        self.app.rng = np.random.default_rng(42)
        for _ in range(40):
            self.frame()
        self.assertFalse(self.app.fruits)
        self.frame()
        self.frame()
        self.assertEqual(len(self.app.fruits), 1)
        self.assertLess(self.app.fruits[0].velocity[1], 0)
        self.app._handle_key(ord("p"))
        self.frame(elapsed=30)
        self.app._handle_key(ord("p"))
        self.frame()
        self.assertEqual(len(self.app.fruits), 1)

    def test_pause_settings_hold_once_and_persist_on_restart(self):
        self.app._handle_key(ord("p"))
        plus = button_point("fruit_count+")
        self.hold(plus, 2.0)
        self.assertEqual(self.app.settings.fruit_count, 2)
        self.frame()
        self.hold(plus, config.BUTTON_HOLD + 0.04)
        self.assertEqual(self.app.settings.fruit_count, 3)
        self.app._handle_key(ord("e"))
        self.app._handle_key(ord("r"))
        self.assertEqual(self.app.settings.fruit_count, 3)
        self.app._handle_key(ord("p"))
        self.hold(button_point("defaults", settings=self.app.settings), config.BUTTON_HOLD + 0.04)
        self.assertEqual(self.app.settings, config.GameSettings())

    def test_adjustments_apply_to_new_wave_only(self):
        self.app.score = 500
        existing = object_at("apple.png", 600, 300)
        self.app.fruits = [existing]
        self.app._handle_key(ord("p"))
        for action in ("pace+", "pace+", "fruit_count+", "fruit_count+", "fruit_count+", "flight_speed+", "bombs"):
            point = button_point(action, settings=self.app.settings).point
            self.assertEqual(self.app._menu_target(SHAPE, point), action)
            self.app._apply_menu_action(action)
        max_button = button_point("fruit_count+", settings=self.app.settings).point
        self.assertIsNone(self.app._menu_target(SHAPE, max_button))
        self.app._handle_key(ord("p"))
        for _ in range(16):
            self.frame()
        self.assertEqual(existing.flight_speed, 1.0)
        self.assertEqual(len(self.app.fruits), 5)
        for fruit in self.app.fruits[1:]:
            self.assertEqual(fruit.flight_speed, 1.25)
            self.assertFalse(fruit.is_bomb())


if __name__ == "__main__":
    unittest.main()
