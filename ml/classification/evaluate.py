"""Evaluate raw argmax decisions and report coverage after abstentions separately."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .dataset import LABELS


def metrics(y, probs, quality_ok, threshold):
    predicted = probs.argmax(1)
    accepted = (probs.max(1) >= threshold) & quality_ok
    report = classification_report(y, predicted, labels=range(4), target_names=LABELS,
                                   output_dict=True, zero_division=0)
    report.update({
        "confusion_matrix": confusion_matrix(y, predicted, labels=range(4)).tolist(),
        "false_negative_rate": float((predicted[y != 0] == 0).mean()),
        "false_positive_rate": float((predicted[y == 0] != 0).mean()),
        "unable_rate": float(1 - accepted.mean()),
        "accepted_count": int(accepted.sum()),
        "accepted_accuracy": float((y[accepted] == predicted[accepted]).mean()) if accepted.any() else None,
    })
    return report


def full_resolution(dataset, run_dir):
    """Check the actual exported model at native JPEG resolution, one crop at a time."""
    import json
    import time
    import cv2
    from .dataset import raw
    from .inference import Classifier, Crop, normalize, quality
    model = Classifier(run_dir / "model.onnx")
    names = json.loads((run_dir / "split.json").read_text())["test"]
    with np.load(run_dir / "features.npz") as cache:
        ref = dict(zip(cache["names"], cache["y"], strict=True))
    elapsed, probs, good = [], [], []
    with raw(dataset) as archive:
        for name in names:
            pixels = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
            start = time.perf_counter()
            good.append(quality(Crop(image)) is None)
            logits = model.model.run(None, {"x": normalize(image)[None]})[0][0]
            e = np.exp(logits - logits.max())
            probs.append(e / e.sum())
            elapsed.append(1000 * (time.perf_counter() - start))
    report = metrics(np.array([ref[n] for n in names]), np.array(probs), np.array(good), model.threshold)
    report["mean_ms"] = float(np.mean(elapsed))
    report["median_ms"] = float(np.median(elapsed))
    report["p95_ms"] = float(np.percentile(elapsed, 95))
    (run_dir / "native.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    from pathlib import Path
    import sys
    print(full_resolution(*map(Path, sys.argv[1:])))
