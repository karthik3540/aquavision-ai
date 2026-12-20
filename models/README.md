# Artifacts

Both CPU ONNX artifacts are tracked separately under their task folders. Together they occupy about 16.2 MB. See manifest.json for revisions, sources, output order, preprocessing, integrity hashes, URLs and metrics. Run python scripts/download_models.py to check or restore missing files from main. A checksum mismatch fails closed. Trust only a reviewed revision of the manifest. Serving never deserializes pickle or PyTorch checkpoints. MODEL_DIR can point to a different trusted folder with the same layout.

The detector emits centers and extents in the padded plane and an object score. NMS IoU is 0.30. The classifier emits four logits with a threshold embedded in ONNX metadata. Unable to assess is a decision rule outside the network. These weights are experimental. See THIRD_PARTY_NOTICES.md for dataset and backbone rights. No commercial clearance is implied.

