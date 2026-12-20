"""Run python -m ml.classification.train data.zip base.onnx run-directory."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import numpy as np
import onnx
from onnx import helper, numpy_helper
from sklearn.model_selection import StratifiedGroupKFold

from ml.contracts import Crop
from .dataset import images, raw, read
from .evaluate import metrics
from .inference import normalize, quality, session

BASE_URL = ("https://huggingface.co/onnxmodelzoo/efficientnet_b0_Opset17/resolve/"
            "e85fe4e72d83bebd0dacee53869c8822a5093aec/efficientnet_b0_Opset17.onnx")
BASE_SHA = "e76596a2b9e27c7c734c38550859105b43fec926f13447a84dad175eb994068a"
SEED = 241


def backbone(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected EfficientNet-B0 model")
    model = onnx.load_from_string(data)
    g = model.graph
    del g.node[-1]
    for w in list(g.initializer):
        if w.name.startswith("classifier."):
            g.initializer.remove(w)
    g.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    g.output[0].CopyFrom(helper.make_tensor_value_info(g.node[-1].output[0],
                                                       onnx.TensorProto.FLOAT, ["N", 1280]))
    onnx.checker.check_model(model)
    return model


def extract(dataset, model, cache):
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return [data[key] for key in ("x", "y", "groups", "ok", "names")]
    engine = session(model.SerializeToString())
    x, y, groups, ok, names = [], [], [], [], []
    with raw(dataset) as archive:
        for image, label, group, name in images(archive):
            x.append(engine.run(None, {"x": normalize(image)[None]})[0][0])
            y.append(label)
            groups.append(group)
            ok.append(quality(Crop(image)) is None)
            names.append(name)
            if len(x) % 100 == 0:
                print("Embedded", len(x), flush=True)
    np.savez(cache, x=x, y=y, groups=groups, ok=ok, names=names)
    return list(map(np.asarray, [x, y, groups, ok, names]))


def probability(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit(x, y, train, val, checkpoint):
    # Full-batch multinomial logistic regression with momentum, frozen encoder.
    design = np.column_stack((x, np.ones(len(x))))
    targets = np.eye(4)[y]
    w = np.zeros((design.shape[1], 4))
    velocity = np.zeros_like(w)
    best, losses, stale = np.inf, [], 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as state:
            w, velocity = state["w"], state["velocity"]
            losses = state["losses"].tolist()
            best = losses[-1]
    for _ in range(len(losses), 200):
        err = probability(design[train] @ w) - targets[train]
        velocity = .85 * velocity + (design[train].T @ err / len(train) + .001 * w)
        w -= .035 * velocity
        prob = probability(design[val] @ w)
        loss = float(-np.log(prob[np.arange(len(val)), y[val]] + 1e-12).mean())
        losses.append(loss)
        stale += 1
        if loss < best:
            best, stale = loss, 0
            np.savez(checkpoint, w=w, velocity=velocity, losses=losses)
        if stale == 12:
            break
    return np.load(checkpoint)["w"], losses


def export(model, weights, threshold, target):
    g = model.graph
    g.initializer.extend([numpy_helper.from_array(weights[:-1].astype("float32"), "w"),
                          numpy_helper.from_array(weights[-1].astype("float32"), "b")])
    g.node.append(helper.make_node("Gemm", [g.output[0].name, "w", "b"], ["logits"]))
    g.output[0].CopyFrom(helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["N", 4]))
    helper.set_model_props(model, {"threshold": str(threshold)})
    onnx.checker.check_model(model)
    onnx.save(model, target)


def run(dataset, base, out):
    out.mkdir(exist_ok=True, parents=True)
    model = backbone(base)
    x, y, groups, ok, names = extract(dataset, model, out / "features.npz")
    split = StratifiedGroupKFold(7, shuffle=True, random_state=SEED)
    val, test, *rest = [idx for _, idx in split.split(x, y, groups)]
    train = np.concatenate(rest)
    partitions = {"train": train, "validation": val, "test": test}
    (out / "split.json").write_text(json.dumps({k: names[idx].tolist()
                                                 for k, idx in partitions.items()}, indent=2))
    weights, losses = fit(x, y, train, val, out / "best.npz")
    probs = probability(x @ weights[:-1] + weights[-1])
    # Choose lowest threshold with >=90% observed accuracy on >=20 accepted validation crops.
    candidates = [.70, .75, .80, .85, .90, .95]
    curve = {c: metrics(y[val], probs[val], ok[val], c) for c in candidates}
    threshold = next((c for c, m in curve.items() if m["accepted_count"] >= 20
                      and m["accepted_accuracy"] >= .90), .95)
    export(model, weights, threshold, out / "model.onnx")
    engine = session(str(out / "model.onnx"))
    with raw(dataset) as archive:
        batch = np.stack([normalize(read(
            archive, name)) for name in names[test[:8]]])
    start = time.perf_counter()
    check = probability(engine.run(None, {"x": batch})[0])
    ms = (time.perf_counter() - start) * 1000 / len(batch)
    np.testing.assert_allclose(check, probs[test[:8]], atol=1e-4)
    report = {
        "seed": SEED, "threshold": threshold, "cpu_ms_per_image_batch8": ms,
        "groups": len(set(groups)), "split_counts": {k: np.bincount(y[idx]).tolist()
                                                    for k, idx in partitions.items()},
        "validation_loss": losses, "validation": curve,
        "test": metrics(y[test], probs[test], ok[test], threshold),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["test"], threshold, ms)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

