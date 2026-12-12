"""Render original, antialiased arcade fruit sprites."""
from __future__ import annotations

import cv2
import numpy as np


SIZE = 256
SUPERSAMPLE = 2
GRID_Y, GRID_X = np.mgrid[:SIZE * SUPERSAMPLE, :SIZE * SUPERSAMPLE].astype(np.float32)
GRID_X /= SUPERSAMPLE
GRID_Y /= SUPERSAMPLE
LEAF = ("cbe863", "619b32", "264e26")
STEM = ("c8975f", "805537", "472921")


def bgr(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (4, 2, 0)], dtype=np.float32)


class Sprite:
    def __init__(self) -> None:
        self.pixels = np.zeros((*GRID_X.shape, 4), dtype=np.uint8)

    def shape(self, points, palette, *, smooth=True) -> np.ndarray:
        points = np.array(points, dtype=np.float32)
        if smooth:
            before = np.roll(points, 1, axis=0)
            after = np.roll(points, -1, axis=0)
            next_after = np.roll(points, -2, axis=0)
            t = np.linspace(0, 1, 16, endpoint=False)[None, :, None]
            a, b, c, d = (p[:, None] for p in (before, points, after, next_after))
            curve = 0.5 * (2*b + (c-a)*t + (2*a-5*b+4*c-d)*t**2 + (3*b-a-3*c+d)*t**3)
            points = curve.reshape(-1, 2)
        mask = np.zeros(GRID_X.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(points * SUPERSAMPLE).astype(np.int32)], 255)
        return self.shade(mask, palette)

    def oval(self, center, axes, palette, angle=0) -> np.ndarray:
        mask = np.zeros(GRID_X.shape, np.uint8)
        cv2.ellipse(mask, tuple(v * SUPERSAMPLE for v in center),
                    tuple(v * SUPERSAMPLE for v in axes), angle, 0, 360, 255, -1)
        return self.shade(mask, palette)

    def shade(self, mask, palette) -> np.ndarray:
        x, y, w, h = cv2.boundingRect(mask)
        region = np.s_[y:y+h, x:x+w]
        local_mask = mask[region]
        opaque = local_mask > 0
        u = (GRID_X[region] * SUPERSAMPLE - x) / w
        v = (GRID_Y[region] * SUPERSAMPLE - y) / h
        glow = np.exp(-((u - 0.31)**2 * 8 + (v - 0.25)**2 * 7))
        gloss = np.exp(-((u - 0.28)**2 * 60 + (v - 0.23)**2 * 105)) * 0.28
        highlight, base, shadow = (bgr(c) for c in palette)
        shade = np.clip((u * 0.32 + v * 0.68 - 0.32) * 1.15, 0, 0.86)[..., None]
        color = base + (shadow - base) * shade
        color += (highlight - color) * np.clip(glow * 0.85 + gloss, 0, 1)[..., None]
        outline = cv2.erode(local_mask, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        color[(outline == 0) & opaque] = base * 0.25 + shadow * 0.75
        self.pixels[region][opaque, :3] = color[opaque].astype(np.uint8)
        self.pixels[region][opaque, 3] = 255
        return mask

    def line(self, points, color, width=2, mask=None, opacity=1.0) -> None:
        ink = np.zeros(GRID_X.shape, np.uint8)
        path = np.rint(np.array(list(points)) * SUPERSAMPLE).astype(np.int32)
        cv2.polylines(ink, [path], False, 255, width * SUPERSAMPLE)
        self.tint(ink, color, mask, opacity)

    def speckles(self, mask, seed, count, color, opacity, elongated=False) -> None:
        rng = np.random.default_rng(seed)
        interior = cv2.erode(mask, np.ones((15, 15), np.uint8))
        x, y, w, h = cv2.boundingRect(interior)
        ink = np.zeros(GRID_X.shape, np.uint8)
        for px, py in zip(rng.integers(x, x + w, count), rng.integers(y, y + h, count)):
            if interior[py, px]:
                axes = (2, 4) if elongated else (rng.integers(1, 4), 2)
                cv2.ellipse(ink, (px, py), axes, -22, 0, 360, 255, -1)
        self.tint(ink, color, mask, opacity)

    def tint(self, ink, color, mask, opacity) -> None:
        visible = ink > 0
        if mask is not None:
            visible &= mask > 0
        self.pixels[visible, :3] = self.pixels[visible, :3] * (1 - opacity) + bgr(color) * opacity

    def leaf(self, x, y, angle=-32) -> None:
        self.oval((x, y), (37, 15), LEAF, angle)

    def finish(self) -> np.ndarray:
        alpha = self.pixels[..., 3]
        x, y, w, h = cv2.boundingRect(alpha)
        x, y = max(0, x - 4), max(0, y - 4)
        crop = self.pixels[y:y+h+8, x:x+w+8]
        reduced = cv2.resize(crop, ((crop.shape[1]+1)//2, (crop.shape[0]+1)//2), interpolation=cv2.INTER_AREA)
        coverage = reduced[..., 3:4].astype(np.float32) / 255
        reduced[..., :3] = np.clip(reduced[..., :3] / np.maximum(coverage, 1/255), 0, 255)
        return reduced


ROUND_FRUIT = {
    "apple": ([(127, 69), (78, 57), (38, 84), (29, 133), (54, 194), (85, 221), (126, 213),
               (166, 222), (199, 190), (222, 124), (210, 80), (173, 57)],
              ("ff9b74", "e63745", "811032")),
    "peach": ([(124, 70), (71, 59), (39, 86), (29, 141), (54, 186), (126, 223), (188, 197),
               (221, 151), (219, 101), (184, 64), (148, 59)],
              ("ffdc93", "fa9374", "c64b65")),
    "pear": ([(123, 54), (84, 68), (76, 111), (49, 152), (44, 193), (73, 221), (125, 229),
              (178, 221), (210, 193), (201, 153), (173, 111), (161, 68)],
             ("f6ed91", "a7bc45", "557a2c")),
    "mango": ([(59, 82), (104, 54), (155, 51), (199, 82), (211, 129), (189, 168), (143, 197),
               (96, 213), (64, 195), (44, 164), (36, 118)],
              ("ffe394", "f6a437", "c75939")),
    "lemon": ([(26, 147), (43, 126), (61, 89), (107, 65), (163, 62), (195, 75), (221, 69), (221, 89),
               (234, 118), (216, 155), (183, 185), (132, 200), (81, 192), (46, 168), (26, 163)],
              ("fff7af", "f9d247", "c08923")),
}


def draw_fruit(name: str) -> np.ndarray:
    sprite = Sprite()
    if name in ROUND_FRUIT:
        points, palette = ROUND_FRUIT[name]
        body = sprite.shape(points, palette)
        if name == "peach":
            sprite.line([(126, 69), (139, 92), (143, 126), (138, 158), (126, 183)],
                        "c64b65", 3, body, 0.42)
        if name == "lemon":
            sprite.speckles(body, 16, 430, "c08923", 0.35)
        else:
            sprite.shape([(121, 72), (120, 43), (132, 32), (141, 41), (132, 71)], STEM)
            sprite.leaf(158, 50)
    elif name == "orange":
        body = sprite.oval((124, 139), (88, 85), ("ffdf91", "f79832", "cf4e21"))
        sprite.speckles(body, 7, 730, "c45d23", 0.35)
        sprite.leaf(151, 57)
    elif name == "watermelon":
        body = sprite.oval((128, 132), (105, 80), ("c9e87b", "6fa94a", "2b5c37"), -12)
        for y in (66, 96, 131, 165, 193):
            t = np.linspace(0, 1, 40)
            x = 18 + 218 * t
            curve = 151 - 40*t + (y-131)*np.sin(t*np.pi) + 4*np.sin(t*2*np.pi)
            sprite.line(zip(x, curve), "2e7039", 12, body, 0.64)
    elif name in ("melon", "kiwi"):
        if name == "melon":
            body = sprite.oval((128, 132), (88, 91), ("f1dca7", "c0a575", "816e45"), 17)
            sprite.speckles(body, 24, 1800, "fff0c4", 0.58, elongated=True)
            sprite.leaf(153, 44)
        else:
            body = sprite.oval((128, 131), (76, 92), ("dbb78c", "a57b56", "654834"), 27)
            sprite.speckles(body, 12, 1800, "664830", 0.62, elongated=True)
            sprite.speckles(body, 14, 850, "e3bd90", 0.62, elongated=True)
    elif name == "banana":
        sprite.shape([(33, 162), (63, 170), (112, 162), (153, 136), (177, 92), (183, 62),
                      (200, 53), (217, 75), (217, 115), (196, 168), (164, 198),
                      (118, 217), (70, 213), (40, 198), (26, 180)],
                     ("fff3ab", "efc746", "b98025"))
        sprite.line([(48, 186), (77, 193), (118, 187), (156, 167), (186, 135), (202, 96)],
                    "ffe9a0", 4, opacity=0.7)
        sprite.shape([(184, 71), (185, 50), (194, 32), (206, 37), (205, 58), (214, 75)], STEM)
    elif name == "pineapple":
        for x, y in [(98, 68), (153, 60), (124, 49), (83, 88), (163, 82)]:
            sprite.shape([(128, 114), (x-13, y+11), (x, y-32), (x+14, y+11)], LEAF)
        body = sprite.oval((126, 159), (66, 74), ("ffe28d", "eeb24c", "a96b36"))
        for offset in range(-135, 141, 24):
            sprite.line([(48, 140 + offset), (203, 231 + offset)], "995724", 2, body, 0.55)
            sprite.line([(48, 231 + offset), (203, 140 + offset)], "995724", 2, body, 0.55)
        sprite.speckles(body, 6, 550, "ffe8a1", 0.58)
    elif name == "strawberry":
        body = sprite.shape([(128, 64), (69, 60), (41, 89), (47, 137), (77, 191),
                             (126, 226), (166, 204), (212, 141), (216, 92), (187, 63)],
                            ("ff9e82", "e84453", "8e1738"))
        sprite.speckles(body, 8, 190, "ffda83", 0.8, elongated=True)
        for center, angle in [((91, 71), -18), ((160, 72), 32), ((126, 56), 78)]:
            sprite.oval(center, (32, 12), LEAF, angle)
    elif name == "cherries":
        sprite.shape([(78, 160), (85, 92), (122, 45), (138, 35), (146, 43),
                      (132, 54), (98, 96), (88, 162)], STEM)
        sprite.shape([(138, 42), (152, 78), (180, 130), (172, 145), (147, 100), (129, 49)], STEM)
        for center in [(77, 174), (177, 154)]:
            sprite.oval(center, (48, 46), ("ffa19c", "d42f53", "751639"))
        sprite.leaf(165, 41)
    else:
        grapes = name == "grapes"
        berries = ([(81, 94), (130, 85), (172, 99), (72, 137), (119, 132), (171, 141),
                    (93, 177), (146, 176), (119, 207)] if grapes
                   else [(84, 104), (155, 90), (170, 153), (76, 159), (122, 184)])
        palette = ("d5a2ff", "854bac", "42225f") if grapes else ("95bbfa", "4774bf", "273963")
        sprite.leaf(144, 48)
        for x, y in berries:
            radius = 33 if grapes else 43
            sprite.oval((x, y), (radius, radius), palette)
            if not grapes:
                sprite.oval((x + 7, y - 8), (9, 7), ("7691ce", "37508b", "253a6b"))
    return sprite.finish()


def draw_bomb() -> np.ndarray:
    sprite = Sprite()
    sprite.oval((124, 145), (78, 78), ("8993a9", "323a4a", "141820"))
    sprite.oval((127, 78), (24, 12), ("a99476", "726456", "4a3b35"))
    sprite.shape([(121, 76), (126, 55), (139, 40), (167, 33), (171, 39),
                  (148, 45), (136, 57), (132, 77)], STEM)
    sprite.shape([(169, 30), (180, 15), (181, 30), (198, 34), (185, 42), (181, 56), (174, 45),
                  (159, 45), (166, 38)], ("fff7a1", "ff9e3a", "e74a2c"), smooth=False)
    return sprite.finish()
