# What the tests establish

## Counting

The [CPU run](../ml/detection/evaluation.json) used DB4, 20 previously unseen single-prawn images with approximate hand boxes. Precision 72.73%, recall 80.00% at IoU 0.50, AP50 73.80%, AP50–95 28.70%, count MAE 0.10, exact count 18/20. Single class AP equals mAP here. The model is 165,273 bytes. Mean latency 19.94 ms, process working set 81.6 MB. Correct count can coincide with poor localization.

Five mosaics reuse the same images in non-overlapping grids. Precision and recall 95%, AP50 94.06%, AP50–95 38.29%, MAE 0, exact count 5/5. These are synthetic arrangements. There is no independently measured accuracy for crowded trays, empty trays, transparent animals, debris or different phone cameras. The uploaded three-photo composite uses validation specimens.

## Screening

[Full resolution CPU test](../ml/classification/native.json) on 165 held-out individual photos. Four-way argmax accuracy 67.88%, macro F1 0.6642. Treating any abnormal sign as positive before abstention gives 10.28% false negatives and 31.03% false positives. Mean inference including quality checks was 90.87 ms per image excluding decode.

|Source label|Precision|Recall|Predicted healthy|White spot|Black gill|Both|
|---|---:|---:|---:|---:|---:|---:|
|Healthy|78.43%|68.97%|40|10|8|0|
|White spot|65.38%|72.34%|0|34|0|13|
|Black gill|65.22%|53.57%|10|0|15|3|
|Both|58.97%|71.88%|1|8|0|23|

The validation-selected 0.85 threshold and quality gates rejected 129/165 photos (78.18%). Of 36 accepted, 34 matched the source label. High rejection limits usefulness. The [quarter-resolution training evaluation](../ml/classification/metrics.json) is separate. Browser canvas resampling and edge estimates can differ from OpenCV. No accuracy estimate for actual tray crops, no calibrated infection probabilities and no evidence of clinical validity.

## Software checks

Python tests cover NMS, overlapping boxes, batch order, abstentions, image limits, missing models, empty results, aggregation and concurrency. Browser fixture tests exercise the camera picker fallback, zoom, pan, filters and downloads. Real browser runs used the public samples at 1280 and 390 CSS pixels. A phone sensor, permission prompts, physical Safari and Android browsers remain untested. No fixture is imported by the application.


## Orientation stress check

Running the real detector on the three-image sample yielded three detections horizontally and two after 90-degree rotation. Gaussian blur yielded three. Plain and regular grid synthetic backgrounds both returned zero. Only the detector was run here, bypassing the API quality gate. The test checks coordinates and records counts. It does not require rotation invariance. Repeat with python -m pytest -s tests/integration/test_stress.py. The missed animal after rotation is a concrete reason to review every box.
