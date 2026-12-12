"""Game entities, trajectories, and swept sprite hit testing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config


@dataclass
class Fruit:
    kind: str
    position: np.ndarray
    velocity: np.ndarray
    radius: float
    sprite_name: str
    value: int
    flight_speed: float = 1.0

    def is_bomb(self) -> bool:
        return self.kind == "bomb"


@dataclass
class FruitHalf:
    sprite: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    scale: float
    born_at: float
    spin: float


@dataclass
class Splash:
    position: np.ndarray
    color: tuple[int, int, int]
    velocities: np.ndarray
    born_at: float
    cut_center: np.ndarray
    cut_axis: np.ndarray
    cut_radius: float
    duration: float = 0.40


def spawn_wave(width: int, height: int, score: int, rng: np.random.Generator,
               settings: config.GameSettings) -> list[Fruit]:
    bomb_chance = min(config.BOMB_PROBABILITY_CAP, config.BOMB_PROBABILITY_BASE + score * config.BOMB_PROBABILITY_GAIN)
    bomb_slot = int(rng.integers(settings.fruit_count + 1)) if settings.bombs and rng.random() < bomb_chance else None
    target_count = settings.fruit_count + int(bomb_slot is not None)
    lane_width = width / target_count
    speed = config.FLIGHT_OPTIONS[settings.flight_speed][1]
    return [
        spawn_fruit(height, rng, (i * lane_width, (i + 1) * lane_width), speed, i == bomb_slot)
        for i in range(target_count)
    ]


def spawn_fruit(height: int, rng: np.random.Generator, lane: tuple[float, float],
                flight_speed: float, is_bomb: bool) -> Fruit:
    if is_bomb:
        sprite_name, size_scale, value = "bomb.png", 1.0, 0
    else:
        sprite_name, size_scale, value = config.FRUIT_CATALOG[rng.integers(len(config.FRUIT_CATALOG))]

    scale = height / config.CAMERA_HEIGHT
    lane_width = lane[1] - lane[0]
    radius = min(rng.uniform(config.FRUIT_MIN_RADIUS, config.FRUIT_MAX_RADIUS) * size_scale * scale, lane_width * 0.4)
    margin = radius + lane_width * 0.07
    left, right = lane[0] + margin, lane[1] - margin
    x = rng.uniform(left, right)
    y = height + radius + 8 * scale
    apex = max(radius, height * rng.uniform(0.24, 0.42))
    gravity = config.GRAVITY * scale * flight_speed**2
    vy = -np.sqrt(2 * gravity * (y - apex))
    flight_time = -2 * vy / gravity
    landing_x = float(np.clip(x + rng.uniform(-0.42, 0.42) * lane_width, left, right))
    vx = (landing_x - x) / flight_time
    return Fruit(
        kind="bomb" if is_bomb else "fruit",
        position=np.array([x, y], dtype=float),
        velocity=np.array([vx, vy], dtype=float),
        radius=radius,
        sprite_name=sprite_name,
        value=int(value),
        flight_speed=flight_speed,
    )


def sprite_scale(fruit: Fruit, sprite: np.ndarray) -> float:
    return 2 * fruit.radius / max(sprite.shape[:2])


def swept_hit(start: np.ndarray, end: np.ndarray, mask: np.ndarray, scale: float) -> float | None:
    """Return the first hit fraction along a blade segment relative to the fruit."""
    height, width = mask.shape
    size = np.maximum(1, np.rint(np.array([width, height]) * scale))
    origin = (start / size + 0.5) * [width, height]
    destination = (end / size + 0.5) * [width, height]
    limits = np.array([width, height])
    if np.any(np.minimum(origin, destination) >= limits) or np.any(np.maximum(origin, destination) < 0):
        return None
    steps = max(1, int(np.ceil(np.linalg.norm(destination - origin))))
    points = np.floor(np.linspace(origin, destination, steps + 1)).astype(int)
    inside = np.all((points >= 0) & (points < limits), axis=1)
    candidates = np.flatnonzero(inside)
    coordinates = points[candidates]
    hits = candidates[mask[coordinates[:, 1], coordinates[:, 0]]]
    return float(hits[0] / steps) if hits.size else None
