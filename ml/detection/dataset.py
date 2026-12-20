"""Manual XYXY body extents at 160x120 (excluding antennae), s{n}_1.png."""

from pathlib import Path

import cv2
import numpy as np

TRAIN = {
    2: (41, 45, 104, 108),
    3: (48, 46, 119, 95),
    9: (16, 8, 89, 40),
    13: (85, 10, 119, 83),
    17: (42, 25, 63, 109),
    18: (64, 54, 114, 119),
    19: (53, 84, 128, 115),
    20: (70, 52, 131, 114),
    22: (87, 50, 122, 118),
    23: (34, 76, 107, 120),
    24: (30, 8, 100, 59),
    25: (29, 0, 103, 17),
    28: (101, 43, 127, 120),
    30: (25, 2, 80, 70),
    33: (78, 44, 112, 120),
    34: (14, 1, 90, 32),
    37: (82, 46, 122, 119),
    38: (61, 51, 113, 119),
    40: (27, 17, 96, 73),
    46: (31, 8, 109, 56),
    50: (40, 6, 77, 85),
    51: (65, 9, 108, 84),
    52: (26, 19, 101, 67),
    54: (31, 3, 113, 33),
}
VALID = {14: (23, 0, 102, 25), 16: (16, 39, 98, 62), 18: (73, 0, 121, 78)}
BASE = "https://huggingface.co/datasets/DeepanSadhukhan/vannamei-shrimp-biomass-dataset/resolve/0000d38824377c03318e3cb0d775a808261f8f80/"


def load(root, folder, labels):
    import hashlib

    seen = set()
    for n, box in labels.items():
        name = f"{folder}/s{n}_1.png"
        path = Path(root) / name
        if not path.exists():
            import requests

            path.parent.mkdir(parents=True, exist_ok=True)
            res = requests.get(BASE + name, timeout=60)
            res.raise_for_status()
            path.write_bytes(res.content)
        im = cv2.imread(str(path), 0)
        if im is None or im.shape != (480, 640):
            raise ValueError(name)
        digest = hashlib.sha256(im).digest()
        if digest in seen:
            raise ValueError("Duplicate " + name)
        seen.add(digest)
        yield (
            cv2.resize(im, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32),
            box,
        )


def patches(images):
    out = []
    for im, (x, y, r, b) in images:
        p = im[y:b, x:r]
        contrast = np.maximum(0, np.percentile(p, 82) - p).astype("f")
        contrast = np.maximum(0, contrast - 4)
        out.append(contrast)
    return out


def example(cuts, rng, size=96):
    u = rng.uniform
    im = cv2.resize(rng.uniform(-18, 18, (4, 4)).astype("f"), (size, size)) + u(90, 229)
    for _ in range(rng.randint(5)):
        cv2.line(
            im,
            tuple(rng.randint(size, size=2)),
            tuple(rng.randint(size, size=2)),
            u(50, 250),
            rng.randint(1, 7),
        )
    for _ in range(rng.randint(26)):
        cv2.circle(im, tuple(rng.randint(size, size=2)), rng.randint(2), u(10, 240), -1)
    target = np.zeros((5, size // 4, size // 4), "f")
    for _ in range(rng.choice([0, 1, 1, 1, 2, 2, 3])):
        p = cuts[rng.randint(len(cuts))]
        h, w = p.shape
        scale = u(15, 76) / max(h, w)
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), u(0, 360), scale)
        mat[:, 2] += rng.uniform(12, size - 12, 2) - [w / 2, h / 2]
        blob = cv2.warpAffine(p, mat, (size, size))
        x, y, w, h = cv2.boundingRect((blob > blob.max() * 0.22).astype("uint8"))
        if max(w, h) < 10 or min(w, h) < 3:
            continue
        cx, cy = (x + w / 2) / 4, (y + h / 2) / 4
        j, i = int(cx), int(cy)
        if target[4, max(i - 3, 0) : i + 4, max(j - 3, 0) : j + 4].any():
            continue
        target[:, i, j] = [
            cx - j - 0.5,
            cy - i - 0.5,
            np.log(w / 24),
            np.log(h / 24),
            1,
        ]
        im -= blob * u(0.55, 1.45)
    im += rng.normal(0, u(0, 6), im.shape)
    return np.clip(im, 0, 255) / 255, target


TEST = {
    1: (45, 39, 72, 94),
    2: (32, 60, 88, 77),
    3: (58, 64, 115, 86),
    4: (48, 50, 111, 74),
    5: (42, 73, 100, 92),
    6: (57, 69, 119, 87),
    7: (54, 56, 108, 75),
    8: (50, 63, 107, 83),
    9: (47, 66, 102, 85),
    10: (43, 63, 102, 88),
    11: (53, 73, 111, 96),
    12: (57, 77, 113, 98),
    13: (47, 54, 104, 84),
    14: (48, 58, 103, 84),
    15: (50, 70, 103, 90),
    16: (52, 68, 106, 85),
    17: (56, 78, 116, 91),
    18: (50, 64, 105, 86),
    19: (44, 67, 101, 86),
    20: (43, 69, 105, 89),
}
