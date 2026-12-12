"""Classify the player's hand and track their index fingertip."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class HandLandmark:
    point: tuple[float, float]
    open_palm: bool
    pointing: bool


class HandTracker:
    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def locate_hand(self, frame: np.ndarray) -> HandLandmark | None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._hands.process(rgb_frame)
        if not results.multi_hand_landmarks:
            return None

        height, width = frame.shape[:2]
        landmarks = results.multi_hand_landmarks[0].landmark
        points = np.array([(p.x * width, p.y * height, p.z * width) for p in landmarks])
        straight = []
        for base in (5, 9, 13, 17):
            finger = points[base:base + 4]
            length = np.linalg.norm(np.diff(finger, axis=0), axis=1).sum()
            reach = np.linalg.norm(finger[-1] - finger[0])
            straight.append(length > 0 and reach / length > 0.84)
        return HandLandmark(
            point=tuple(points[8, :2]),
            open_palm=all(straight),
            pointing=straight[0] and sum(straight[1:]) <= 1,
        )

    def close(self) -> None:
        self._hands.close()
