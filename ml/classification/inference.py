"""RGB crop screening. Quality gates are conservative heuristics, not disease tests."""
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
import onnxruntime as ort

from ml.contracts import Category, Crop, Screen

CLASSES = get_args(Category)[:4]


def normalize(image):
    # Fit the entire specimen without discarding its head or tail.
    h, w = image.shape[:2]
    scale = 224 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    x = np.zeros((224, 224, 3), np.float32)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    pixels = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    x[y0:y0+nh, x0:x0+nw] = (pixels / 255. - [.485, .456, .406]) / [.229, .224, .225]
    return x.transpose(2, 0, 1)


def quality(crop):
    h, w = crop.image.shape[:2]
    if min(h, w) < 64 or max(h, w) < 150:
        return "too_small", "Move closer so the prawn fills the frame."
    if crop.occlusion > .25 or crop.clipped:
        return "obstructed", "Show the full prawn separately, including the head and gills."
    gray = cv2.cvtColor(crop.image, cv2.COLOR_RGB2GRAY)
    scale = 320 / max(h, w)
    gray = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_AREA)
    if gray.std() < 12 or np.mean((gray < 8) | (gray > 247)) > .7:
        return "poor_visibility", "Use even lighting without glare."
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 28:
        return "blurred", "Refocus and hold the camera steady."
    return None


def uncertain(reason):
    return Screen("unable_to_assess", None, reason[0], [reason[1]])


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


class Classifier:
    def __init__(self, path: Path):
        self.model = session(str(path))
        self.threshold = float(self.model.get_modelmeta().custom_metadata_map["threshold"])
        if not .5 <= self.threshold <= 1 or self.model.get_outputs()[0].shape[-1] != 4:
            raise ValueError("Incompatible screening model")

    def screen(self, crops: list[Crop]) -> list[Screen]:
        output = []
        eligible = []
        for i, crop in enumerate(crops):
            issue = quality(crop)
            if issue is None:
                eligible.append(i)
                issue = "uncertain", "A clearer individual close-up is needed."
            output.append(uncertain(issue))

        for start in range(0, len(eligible), 8):
            ids = eligible[start:start+8]
            batch = np.stack([normalize(crops[i].image) for i in ids])
            logits = self.model.run(None, {"x": batch})[0]
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            for i, probs in zip(ids, exp / exp.sum(axis=1, keepdims=True), strict=True):
                if probs.max() >= self.threshold:
                    output[i] = Screen(CLASSES[int(probs.argmax())], float(probs.max()),
                                       "acceptable", [])
        return output
