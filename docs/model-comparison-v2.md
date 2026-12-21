# AquaVision model comparison

**Decision: retain [v1](https://github.com/karthik3540/aquavision-ai/tree/v1) in production.** V2 improves consistency and simulated crowd counts, but loses accuracy on original photos and screens fewer individuals. There are no measured results on independent real check trays. These small development benchmarks cannot certify a farm deployment.

## Counting

[Paired results](../candidates/v2/detection/metrics.json) · [validation sweep](../candidates/v2/detection/selection.json) · [reproduced baseline](../candidates/baseline-detection.json)

|Measure|v1|v2-rc1|
|---|---:|---:|
|Network|Center CNN|Same backbone, four rotated views|
|Original DB2 training specimens|24|33 including the original 24|
|Full tray training photos|0|0|
|Synthetic training scenes|8,400|8,400 inherited + 2,400 additional|
|Confidence / NMS IoU|0.30 / 0.30|0.35 / 0.30|
|Precision at IoU 0.50|72.73%|68.00%|
|Recall|80.00%|85.00%|
|AP50|73.80%|74.84%|
|AP50–95|28.70%|18.51%|
|Count MAE|0.10|0.25|
|Exact count|18/20|15/20|
|Same count across four rotations|16/20|20/20|
|Correct at all four rotations|16/20|15/20|
|Mean CPU latency, excluding decode|39.7 ms|108.7 ms|
|ONNX bytes|165,273|206,794|

The first six quality measures use one original image per DB4 specimen and approximate manual body boxes. AP is single-class mAP, with proposals above 0.01 after NMS and 101 recall levels. The rotation experiment reuses those 20 images at 0, 90, 180 and 270 degrees. Identical counts can be consistently wrong. The earlier standalone baseline also reproduced 18/20 and the same localization metrics. Wall times vary with CPU load.

The second stage fine-tuned from the original best checkpoint with AdamW for six epochs, changing the maximum attempted density from three to eight, shortening minimum center separation and varying mesh, contrast, JPEG compression, flips, scale and partial overlap. The comparison bundles changes. It cannot attribute an improvement to a single augmentation. V2 compares single and four-view exports on three DB3 source photos and 15 DB3-derived synthetic scenes. Selection uses 40% each real and synthetic F1, 10% each rotation correctness and synthetic exact count. This tiny validation set is a key limitation. DB4 was excluded from training and selection. Earlier v1 development already reported DB4, so reserve a new blind farm cohort for the next decision.

### Simulations only

|Subset|v1|v2-rc1|
|---|---:|---:|
|Five 2×2 non-overlapping mosaics, exact|5/5|5/5|
|15 procedural scenes with 0–55 individuals, count MAE|15.20|7.87|
|Same scenes, precision / recall|30.49% / 8.22%|48.50% / 31.91%|
|11 scenes with any pair of reference boxes above IoU 0.05, MAE|20.45|10.00|
|Two synthetic empty scenes, detected counts|3 and 0|5 and 0|

Overlap figures are scene metrics, not recall of occluded individuals. The 55-object simulation returned 28 detections with v2. Accurate simulation masks and real tray reflectance are unavailable. Dense counting remains unreliable. Four-view NMS cannot reconstruct invisible bodies. Tiling and higher resolution could help small animals but introduce boundary duplicates. Instance masks require verified per-animal annotations. YOLO11n, YOLOv8n and their segmentation variants lack verified accessible tray training assets and need [licensing review](https://www.ultralytics.com/license). RT-DETR and other larger detectors would add browser cost with no evidence of benefit here. The current small network allowed genuine transfer from a known shrimp checkpoint on CPU.

## Visible screening

[Native v1](../candidates/baseline-native.json) · [v2 and validation risk curve](../candidates/v2/classification/metrics.json) · [kernel experiment and paired baseline](../candidates/classification-metrics.json) · [final convolution validation](../candidates/tuned-validation.json)

Both models used the same 820 training, 164 validation and 165 test images from 416 specimen-prefix groups. The grouped filename lists were checked against the original run. Training feature extraction used quarter-resolution JPEG decode. Native evaluation used 2048-square originals, fitted into 224-square RGB with zero padding in standardized space. Quality checks are separate. These are curated individual images. No labelled detector-crop benchmark exists.

|Measure|v1|v2-rc1|
|---|---:|---:|
|EfficientNet-B0|Frozen, final mean pool + linear|Frozen, four intermediate mean/max pools + final mean pool, ridge|
|ONNX bytes|16,025,240|16,040,134|
|Raw accuracy|112/165 (67.88%)|110/165 (66.67%)|
|Macro F1|0.6642|0.6295|
|Raw abnormal → clear|10.28%|16.82%|
|Raw clear → abnormal|31.03%|20.69%|
|Accepted at 0.85|36/165 (21.82%)|28/165 (16.97%)|
|Correct among accepted|34/36 (94.44%)|27/28 (96.43%)|
|Abstention|78.18%|83.03%|
|Accepted abnormal → clear count|0|0|
|10-bin expected calibration error|0.0562|0.1219|
|Negative log likelihood|0.7174|0.7780|
|Multiclass Brier|0.4297|0.4398|
|CPU mean incl. quality, excluding decode, separate runs|104.4 ms|98.7 ms|

All test abstentions came from uncertainty. None came from resolution, blur, clipping, overlap or glare on these isolated photographs. Accepted accuracy is conditional on different subsets. A higher percentage on fewer images does not establish better safety. The probabilities are model scores, never infection risk.

### Per-class performance and confusion matrices

|Source label|v1 precision / recall|v2 precision / recall|v1 predicted counts|v2 predicted counts|
|---|---|---|---|---|
|Clear|78.43 / 68.97%|71.88 / 79.31%|40, 10, 8, 0|46, 11, 1, 0|
|Spot|65.38 / 72.34%|59.65 / 72.34%|0, 34, 0, 13|1, 34, 0, 12|
|Gill|65.22 / 53.57%|90.00 / 32.14%|10, 0, 15, 3|17, 1, 9, 1|
|Both|58.97 / 65.63%|61.76 / 65.63%|1, 8, 0, 23|0, 11, 0, 21|

Columns in each count vector follow the same row order. Gill recall is the biggest regression. Validation temperature scaling lowered the multilevel head's validation ECE from 0.244 to 0.082 but did not beat v1 on the test set. A validation-only cutoff of 0.70 would accept roughly 49% at only 79% accuracy and introduce eight false-clear decisions. We did not use it.

- The RBF kernel trial used the same 820 training features. No threshold met all three validation conditions of at least 20 accepted, at least 90% correct and zero false-clear calls above the baseline floor. Its fail-closed 0.99 threshold rejected every test image. Raw accuracy was 67.27%. This is a rejected experiment.
- The fine-tuning trial froze the feature extractor through the last block, trained the head for one epoch, then unfroze the 1×1 head convolution with one tenth the classifier learning rate, inverse square-root class weighting and early stopping. Best epoch 2 of 4. At 0.85, 24/25 accepted validation calls were correct before quality filtering, including one erroneous clear call among the 25. Higher cutoffs lost too much coverage. Test evaluation was withheld. No successful fine-tuning claim.
- Larger B2, ResNet50 and ConvNeXt Tiny would require new encoder downloads and additional mobile profiling. ResNet18 and MobileNetV3 remain comparison options. None has been measured here. The [corner probe](dataset-quality-v2.md) makes a matched-background data collection more urgent than a larger backbone.

## Browser and model integration

[Raw results](../candidates/browser.json) cover all four public samples using the same branch adapter with each model pair. Chrome ran headless at 390 CSS pixels on a Windows laptop, without mobile CPU emulation. Local HTTP assets exclude internet transfer. Warm times use the median of three runs after one first inference. The group sample took 46.4 ms v1 and 128.9 ms v2 warm, 1.26 s and 1.56 s first call. Warm close-ups took 254–285 ms and 176–208 ms respectively. JS heap snapshots reached roughly 35 MB, excluding native browser and WASM memory. No peak mobile RAM claim.

Python and Chrome matched counts and categories on all four samples per version. V2 missed the challenging single subject and abstained on the spotted example in both clients. The RGB conversion, CHW ordering, padding, normalization, restored exclusive boxes, class order, score and NMS thresholds agree. Canvas interpolation and JPEG decoding differ from Python. Maximum coordinate discrepancy was one pixel. Maximum exposed score gap was 0.01461 for v1 and 0.00408 for v2. Opt-in OpenCV.js linear/area resampling reduced these gaps to 0.00038 and 0.00064. Full bitwise parity, including edge-based blur checks and browser image decoding, remains unproven. OpenCV.js costs another 10.4 MB before compression. This path is laboratory-only.

The browser caches model sessions lazily and checks SHA-256. This branch groups up to four eligible crops in one ONNX call and restores abstentions in order. A mixed eligible/ineligible test exercised both dynamic models. [WASM](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) remains the portable CPU default. [WebGPU](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html), worker transfer, FP16 and INT8 are not production changes. Revisit with physical devices and a held-out accuracy budget. The current evidence does not justify precision loss or a new acceleration dependency.

From frontend/ after npm ci --legacy-peer-deps, install benchmark dependencies outside the repository and run the following in PowerShell. The parity harness loads the real adapter and local model bytes in Chrome. No farm data is used.

~~~powershell
npm install --prefix ../../bench --ignore-scripts onnxruntime-web@1.22.0 @techstark/opencv-js@4.10.0-release.1
foreach ($mode in 'canvas','cv') {
  node tests/parity.mjs ../models ../../bench/node_modules "../../bench/v1-$mode.json" $mode
  node tests/parity.mjs ../candidates/v2 ../../bench/node_modules "../../bench/v2-$mode.json" $mode
}
Set-Location ..
python -m scripts.parity ../bench ../bench/report.json
~~~

From the repository root, follow [farm evaluation](farm-data-collection-guide.md). For a local candidate server set $env:MODEL_DIR='candidates/v2' then start the API with the regular frontend build. Unset the variable and restart to revert. Production remains on main. The immutable v1 tag points to the original source, both ONNX files and manifest. Restore them together in a reviewed commit if a later promotion needs rollback. Do not force-push. Run both test suites and the live browser smoke test after any deployment.

