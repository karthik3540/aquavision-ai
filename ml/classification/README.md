# Visual screening

This is a transfer-learning experiment on individual shrimp photographs. Its inputs are RGB images. A crop must have at least 64 pixels on its short side and 150 on its long side. Truncation, overlap above 25%, low contrast, extreme brightness and weak edges trigger abstention. These visibility heuristics cannot establish that a particular body part is visible. A close-up should contain exactly one entire prawn. The classifier cannot check the species or reject every unrelated image.

The encoder is frozen [timm EfficientNet-B0, opset 17](https://huggingface.co/onnxmodelzoo/efficientnet_b0_Opset17/tree/e85fe4e72d83bebd0dacee53869c8822a5093aec), Apache-2.0 according to the model card. The trainer verifies the LFS SHA-256, removes the original head, changes the static batch dimension to dynamic, and learns a four-output head on 1,280 pooled features. The exact original pretraining recipe is not documented on the model card. RGB pixels are scaled by 1/255, standardized with ImageNet means and standard deviations, and fitted within a 224-square canvas using zero padding after normalization. Output order is Healthy, WSSV, BG, WSSV_BG. Softmax is an uncalibrated model score.

Download [ShrimpDiseaseImageBD v3](https://doi.org/10.17632/jhrtdj9txm.3) under CC BY 4.0. The notebook downloads this archive and the encoder. To reproduce from the repository root with Python, install the runtime requirements plus onnx and scikit-learn and run the following commands in a disposable training directory on a drive with 1 GB spare.

~~~sh
curl -fL --retry 3 https://data.mendeley.com/public-api/zip/jhrtdj9txm/download/3 -o data.zip
curl -fL --retry 3 https://huggingface.co/onnxmodelzoo/efficientnet_b0_Opset17/resolve/e85fe4e72d83bebd0dacee53869c8822a5093aec/efficientnet_b0_Opset17.onnx -o base.onnx
python -m ml.classification.train data.zip base.onnx screening-run
~~~

Use a fresh run directory if changing data, encoder, preprocessing or training settings. Repeating the command reuses cached features and resumes at the best validation loss checkpoint. The notebook plots validation loss and a test confusion matrix. The trainer writes model.onnx with the chosen threshold, split.json, metrics.json, best.npz and features.npz. Only the ONNX file is needed for inference.

JPEG decoding at quarter resolution limits RAM during training. Pixel duplicates are excluded at that resolution. Seven stratified grouped folds separate specimen filename prefixes, with five for training, one for validation and one for testing. Farm and session IDs are unavailable. No color augmentation is applied. Validation selects the lowest candidate threshold with at least 20 accepted crops and at least 90% observed accuracy among them. The fallback is 0.95 if none qualify. Raw metrics include all test images before quality and confidence gates. False negatives are abnormal labels predicted Healthy. False positives are Healthy labels predicted as any abnormality. Accepted accuracy and coverage use the gates. Full-resolution inference can differ from quarter-resolution evaluation.

The visible labels are proxies. The model can learn background, lighting or capture artifacts. Curated individual photos cannot validate screening on crowded trays or establish an infectious diagnosis.

## Observed performance

The run grouped 1,149 images by 416 specimen prefixes into 820 training, 164 validation and 165 test images. Each specimen supplied between one and three views. See [training and validation output](metrics.json) and [native JPEG verification](native.json). Reproduce the latter after training with the command below.

~~~sh
python -m ml.classification.evaluate data.zip screening-run
~~~

At full 2048 × 2048 resolution the exported graph achieved 67.88% raw test accuracy and 0.664 macro F1. At a score threshold of 0.85, 129 of 165 crops were unassessable and 34 of 36 accepted labels were correct. The high rejection rate limits practical usefulness. Mean CPU latency was 90.9 ms per crop including quality checks and inference, excluding decoding. The benchmark evaluated all images even when the quality gate would skip them in deployment.
