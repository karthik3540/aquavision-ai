# Detection lab notes

This is an experimental detector for relatively dark prawns against lighter trays. No downloaded detector checkpoint was loaded. A 9-layer center-prediction CNN with a five-channel head learns from scratch on composited, randomly oriented grayscale cutouts. Local mean subtraction, focal loss and log width/height regression keep CPU training practical. It has no segmentation masks. The center heatmap uses stride 16 in a 640-square letterbox, so close overlaps and small transparent animals are particularly hard. Scores are model outputs, not calibrated probabilities.

## Reproduce

From the repo root in a fresh environment with backend dependencies installed:

    python -m pip install torch onnx requests psutil
    python -m ml.detection.train datasets run
    python -m ml.detection.evaluate datasets run/model.onnx --split DB3
    python -m ml.detection.evaluate datasets run/model.onnx --split DB4

Pass --resume to continue from a trusted local run/last.pt. Select operating thresholds on validation data only. The notebook plots loss and downloads the best ONNX export. Never overwrite production weights without changing their manifest. For tray-specific data use a separately reviewed one-class detector with the same xywh+score export and evaluate again.

## Source and split

Ramírez-Coronel et al. (2024), [Mendeley Data V2](https://doi.org/10.17632/h8tcn6ykky.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [mirror](https://huggingface.co/datasets/DeepanSadhukhan/vannamei-shrimp-biomass-dataset). Hand-marked approximate bounding boxes excluding antennae at quarter size. One image per selected specimen, keeping original and all augmented variants in one partition. Training uses 24 DB2 specimens, validation uses three DB3 specimens, and testing uses all 20 DB4 specimens at frame index 1. DB2 and DB3 use different capture groups at the same farm. DB4 is an academic pond group. The test images show one animal each. These figures cannot estimate counting accuracy on populated or empty farm check trays. AP uses 101 recall points with a 0.01 confidence floor after NMS. Latency includes preprocessing and postprocessing but excludes loading and image decode. RSS is the total process working set at the end of the test.
