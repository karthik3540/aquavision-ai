"""Evaluate original, single-specimen images and derived two-by-two mosaics."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .dataset import TEST, VALID, load
from .inference import THRESHOLD, Detector


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    s = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return s / max(area(a) + area(b) - s, 1)


def metrics(data, cutoff):
    rows = sorted(
        (
            (d.detection_confidence, k, d.bounding_box)
            for k, (truth, dets) in enumerate(data)
            for d in dets
        ),
        reverse=True,
    )
    total = sum(len(t) for t, _ in data)
    errors = [
        abs(len(t) - sum(d.detection_confidence >= cutoff for d in ds))
        for t, ds in data
    ]
    aps = []
    for step in range(10):
        remaining = [list(t) for t, _ in data]
        tp = []
        for p, k, b in rows:
            overlap, j = max(
                ((iou(b, a), j) for j, a in enumerate(remaining[k])), default=(0, -1)
            )
            tp.append(overlap >= 0.50 + step * 0.05)
            if tp[-1]:
                remaining[k].pop(j)
        hits = np.cumsum(tp)
        prec = hits / np.arange(1, len(rows) + 1)
        rec = hits / max(1, total)
        aps.append(
            float(
                np.mean([prec[rec >= t].max(initial=0) for t in np.linspace(0, 1, 101)])
            )
        )
        if not step:
            n = sum(p >= cutoff for p, k, b in rows)
            precision = sum(tp[:n]) / max(1, n)
            recall = sum(tp[:n]) / max(1, total)
    return {
        "images": len(data),
        "threshold": cutoff,
        "precision": precision,
        "recall": recall,
        "AP50": aps[0],
        "AP50_95": float(np.mean(aps)),
        "MAE": float(np.mean(errors)),
        "exact": float(np.mean(np.array(errors) == 0)),
    }


def evaluate(root, model, split="DB4", cutoff=THRESHOLD):
    model = Path(model)
    det = Detector(model)
    labels = TEST if split == "DB4" else VALID
    list(load(root, split, labels))
    data = []
    elapsed = []
    frames = []
    mosaics = []
    for n, box in labels.items():
        image = cv2.imread(str(Path(root) / split / f"s{n}_1.png"))[:, :, ::-1]
        start = perf_counter()
        ds = det.detect(image, 0.01)
        elapsed.append(1000 * (perf_counter() - start))
        data.append(([tuple(4 * i for i in box)], ds))
        frames.append(image)
        if len(frames) == 4:
            mosaic = np.vstack([np.hstack(frames[:2]), np.hstack(frames[2:])])
            truth = []
            for k, (boxes, _) in enumerate(data[-4:]):
                x, y, r, b = boxes[0]
                dx, dy = 640 * (k % 2), 480 * (k // 2)
                truth.append((x + dx, y + dy, r + dx, b + dy))
            mosaics.append((truth, det.detect(mosaic, 0.01)))
            frames = []
    result = metrics(data, cutoff)
    if mosaics:
        result["derived_2x2_mosaics"] = metrics(mosaics, cutoff)
    result.update(
        split=split, mean_ms=float(np.mean(elapsed)), model_bytes=model.stat().st_size
    )
    try:
        import psutil

        result["process_rss_bytes"] = psutil.Process().memory_info().rss
    except ImportError:
        pass
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("model")
    ap.add_argument("--split", choices=["DB3", "DB4"], default="DB4")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.root, a.model, a.split, a.threshold), indent=2))
