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

## Baseline run

The bundled baseline used Python 3.14 and torch 2.16.0+cpu, seed 41, AdamW, 10 epochs, 70 steps per epoch and 12 synthetic training scenes per step. The paired training and validation losses in loss.json selected epoch 10. A DB3 comparison of score thresholds 0.25 through 0.50 at increments of 0.05 with NMS at 0.40 favored 0.30 by count MAE. Reducing the suppression IoU to 0.30 resolved a duplicate on DB3. The three validation cases are insufficient for general calibration. Lower suppression IoU can merge adjacent real animals.

See evaluation.json for the held-out DB4 measurements. Five derived mosaics concatenate the same 20 test images into non-overlapping 2x2 grids. They are a check of multi-object behavior only. No check-tray labels or annotated overlap cases were available for field evaluation. Only use the model experimentally and check every box visually. Background texture can generate false positives. Retraining on locally collected and grouped check-tray images is essential before operational use.
