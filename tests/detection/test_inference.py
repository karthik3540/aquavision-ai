import numpy as np
import pytest

from ml.contracts import Detection
from ml.detection.evaluate import metrics
from ml.detection.inference import Detector, decode, letterbox


def test_restore_nms_and_clip():
    image = np.zeros((240, 480, 3), np.uint8)
    x, t = letterbox(image)
    assert x.shape == (1, 3, 640, 640)
    boxes = np.array(
        [
            [160, 320, 64, 80, 0.92],
            [163, 320, 64, 80, 0.64],
            [175, 320, 64, 80, 0.2],
            [620, 350, 80, 100, 0.96],
            [101, 30, 100, 30, 0.63],
            [300, 300, 300, 300, np.nan],
        ]
    )
    result = decode(boxes.T[None], t, image.shape)
    assert [d.bounding_box for d in result] == [
        (96, 90, 144, 150),
        (435, 105, 480, 180),
    ]


def test_overlapping_instances_survive():
    raw = np.array([[100, 100, 100, 100, 0.81], [160, 100, 100, 100, 0.89]])
    assert len(decode(raw.T[None], (0, 0, 1, 1), (640, 640))) == 2


def test_no_candidates():
    assert not decode(np.zeros((1, 5, 2)), (0, 0, 1, 1), (600, 300))


def test_metrics():
    a = (0, 0, 20, 20)
    data = [([a], [Detection(a, 0.93), Detection(a, 0.65)]), ([], [])]
    report = metrics(data, 0.4)
    assert report["precision"] == 0.5 and report["recall"] == report["AP50_95"] == 1.0
    assert report["exact"] == report["MAE"] == 0.5


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        Detector(tmp_path / "absent.onnx")
