"""CPU-only detection. Supply trusted, hash-checked AquaVision exports only."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ml.contracts import Detection

SIZE = 640
THRESHOLD = 0.30
NMS = 0.30


def letterbox(image):
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    nx, ny = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - nx) // 2, (SIZE - ny) // 2
    frame = np.full((SIZE, SIZE, 3), 114, np.uint8)
    frame[top : top + ny, left : left + nx] = cv2.resize(image, (nx, ny))
    return frame.transpose(2, 0, 1)[None].astype("f") / 255, (left, top, nx / w, ny / h)


def decode(raw, transform, shape, threshold=THRESHOLD):
    left, top, sx, sy = transform
    h, w = shape[:2]
    boxes, scores = [], []
    for cx, cy, bw, bh, p in raw[0].T:
        if p < threshold or p > 1 or not np.isfinite([cx, cy, bw, bh, p]).all():
            continue
        x = max(0, round((cx - bw / 2 - left) / sx))
        r = min(w, round((cx + bw / 2 - left) / sx))
        y = max(0, round((cy - bh / 2 - top) / sy))
        b = min(h, round((cy + bh / 2 - top) / sy))
        if r - x < 3 or b - y < 3:
            continue
        boxes.append([x, y, r - x, b - y])
        scores.append(float(p))
    out = []
    for i in cv2.dnn.NMSBoxes(boxes, scores, 0.0, NMS):
        x, y, bw, bh = boxes[i]
        out.append(Detection((x, y, x + bw, y + bh), scores[i]))
    return sorted(out, key=lambda item: item.bounding_box[1::-1])


class Detector:
    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            path.read_bytes(), opts, providers=["CPUExecutionProvider"]
        )
        (source,) = self.session.get_inputs()
        if source.shape != [1, 3, SIZE, SIZE] or self.session.get_outputs()[0].shape[
            :2
        ] != [1, 5]:
            raise ValueError("Expected single class NCHW 640 object detector")
        self.name = source.name
        self.threshold = THRESHOLD

    def detect(self, image, threshold=None):
        if threshold is None:
            threshold = self.threshold
        batch, transform = letterbox(image)
        (raw,) = self.session.run(None, {self.name: batch})
        return decode(raw, transform, image.shape, threshold)
