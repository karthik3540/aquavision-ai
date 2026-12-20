"""Test-only logit fixtures for confidence and batch handling."""
from pathlib import Path

import numpy as np
import pytest

from ml.classification.inference import Classifier, Crop, normalize, quality


def clear_crop():
    return Crop(np.random.default_rng(1).integers(0, 255, (240, 180, 3), dtype=np.uint8))


def test_colour_and_padding():
    image = np.zeros((120, 240, 3), np.uint8)
    image[:, :, 0] = 255
    tensor = normalize(image)
    assert tensor.shape == (3, 224, 224)
    assert tensor[0, 112, 112] > 2 and tensor[2, 112, 112] < -1
    assert tensor[:, 0].sum() == 0


def test_quality():
    crop = clear_crop()
    assert quality(crop) is None
    assert quality(Crop(crop.image[:30]))[0] == "too_small"
    assert quality(Crop(crop.image, .4))[0] == "obstructed"
    assert quality(Crop(crop.image, clipped=True))[0] == "obstructed"
    assert quality(Crop(crop.image * 0))[0] == "poor_visibility"
    gradient = np.tile(np.arange(220, dtype=np.uint8)[None, :, None], (220, 1, 3))
    assert quality(Crop(gradient))[0] == "blurred"


def test_low_confidence_and_batch_order():
    class Fixture:
        def run(self, outputs, feed):
            assert feed["x"].shape == (2, 3, 224, 224)
            return [np.array([[1, 1, 1, 1], [0, 0, 10, 0]])]
    engine = Classifier.__new__(Classifier)
    engine.threshold, engine.model = .8, Fixture()
    blocked = Crop(clear_crop().image, 1)
    screens = engine.screen([clear_crop(), blocked, clear_crop()])
    assert screens[0].screening_category == "unable_to_assess"
    assert screens[0].classification_confidence is None
    assert screens[1].quality_status == "obstructed"
    assert screens[2].screening_category == "black_gill_indicators"
    assert engine.screen([]) == []


def test_model_if_installed():
    path = Path("models/classification/model.onnx")
    if not path.exists():
        pytest.skip("Optional screening model unavailable")
    assert len(Classifier(path).screen([clear_crop(), clear_crop()])) == 2
