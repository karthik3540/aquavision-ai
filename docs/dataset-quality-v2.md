# Audited data and shortcuts

## Pacific white shrimp

The local mirror supplied 170 first frames in five source groups, respectively 22, 58, 50, 20 and 20. Original DB2 training cutouts numbered 24. Nine additional approximate body boxes include partial views. The detector fine-tunes on 33 originals. DB3 validation uses three specimens from a separate capture group at the same industrial farm. DB4 uses 20 academic pond specimens for testing. Other DB2 and DB3 specimens remain available for future annotation. The DB5 first frames inspected were very dark and DB1 showed difficult visibility. Keep these for a distinct robustness study. Database IDs are a proxy for sessions. No evidence establishes different biological animals across every capture group.

Use the v2 detection notebook to download the exact source files by pinned revision. The loader checks dimensions and decoded duplicates within each subset. The notebook checks cross-subset equality. Each generated example has known body extents estimated from the warped dark-contrast foreground. They are approximate, without expert masks. Artificial mesh, background brightness, thin lines, feed-sized dots, compression, noise and partial overlaps do not reproduce live transparent animals, realistic reflections, moving water or true wet mesh.

## DiseaseImageBD

[Measured audit](../candidates/quality.json) on v3 found 416 distinct specimen-prefix groups and 1,149 usable raw photographs. Ordered as clear, white spot, black gill, both, the train counts were 287/235/142/156, validation 58/46/28/32 and test 58/47/28/32. No decoded exact duplicates were excluded. No cross-split collisions of the 64-bit thumbnail difference hash were found. This does not rule out similar images, shared farms or misidentified specimens. Both screening pipelines reproduced the original split lists exactly.

All 746 disease label files had corresponding JPEGs and raw-image stems. The audit found 510 class-0 boxes in BG, 3,035 class-0 boxes in WSSV and 413 class-0 plus 1,611 class-1 boxes in the combined folder. No malformed five-field or out-of-bounds rows were observed at 0.001 tolerance. These are lesion regions, not shrimp instances. Never infer that class 0 means the same thing in every folder. Before regional supervision, review the combined mapping with the annotators, verify image alignment and match boxes to per-specimen raw views. Train a localizer only within training groups and use its predicted regions at validation. Giving only diseased individuals their true boxes at test would reveal the label.

A standardized logistic probe on the mean, standard deviation and color percentiles of four 40×40 corners of quarter-size images achieved **53.66% validation accuracy, macro F1 0.430**, versus 35.37% majority accuracy. Corners can include parts of an animal. This is a shortcut warning, not proof of causality. Capture matched cases on the same tray, across farms, light and cameras, with independent sign review. All 165 held-out full-resolution individuals passed the baseline quality gates. Its 129 rejections were due to confidence alone. Tray crops can also fail due to truncation, overlap, blur and resolution.

Reproduce after the screening notebook. Extract the nested annotated ZIP as ann.zip without modifying it. Run from the repository root:

~~~sh
python -m scripts.data_v2.audit data.zip ann.zip multilevel/split.json audit.json
python -m scripts.data_v2.tray D:/private/export D:/private/review
~~~

The COCO utility validates bounds and image sizes, rejects decoded duplicates, draws local labelled overlays, and leaves counts blank by default. Review images with zero animals and high density, ambiguous and overlapping examples, at least 30 per source if available. Verify that each label denotes one visible body, identify missing boxes, check rotations and compare duplicates across sources before approval. Record the source version and keep related sessions in one partition. Only after review, pass --reviewed-class followed by the exact, case-sensitive name for each verified class. Unmapped non-feed labels and crowd regions block automatic counts. Never train on the review or locked test set by default.

