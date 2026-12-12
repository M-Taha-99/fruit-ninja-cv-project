"""Version, cache, and prepare sprites for rendering and hit testing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import ASSET_DIR, FRUIT_CATALOG
from .fruit_art import draw_bomb, draw_fruit


ASSET_VERSION = "4"


class AssetManager:
    def __init__(self, asset_dir: Path = ASSET_DIR) -> None:
        self.asset_dir = Path(asset_dir)
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        version_file = self.asset_dir / ".asset_version"
        outdated = not version_file.exists() or version_file.read_text().strip() != ASSET_VERSION
        self._sprites: dict[str, np.ndarray] = {}
        self._hit_masks: dict[str, np.ndarray] = {}
        for name in [entry[0] for entry in FRUIT_CATALOG] + ["bomb.png"]:
            path = self.asset_dir / name
            sprite = None if outdated or not path.is_file() else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4 or not np.any(sprite[..., 3]):
                sprite = draw_bomb() if name == "bomb.png" else draw_fruit(path.stem)
                if not cv2.imwrite(str(path), sprite):
                    raise OSError(f"Could not write sprite {path}")
            self._sprites[name] = sprite
            mask = (sprite[..., 3] >= 128).astype(np.uint8)
            if name == "bomb.png":
                # The shell sits low in the sprite, below the fuse and spark.
                height, width = mask.shape
                body = np.zeros_like(mask)
                cv2.circle(body, (width // 2, round(height * 0.62)), round(width * 0.45), 1, -1)
                mask &= body
            else:
                mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            self._hit_masks[name] = mask.astype(bool)
        if outdated:
            version_file.write_text(ASSET_VERSION, encoding="ascii")

    def get(self, name: str) -> np.ndarray:
        return self._sprites[name]

    def hit_mask(self, name: str) -> np.ndarray:
        return self._hit_masks[name]
