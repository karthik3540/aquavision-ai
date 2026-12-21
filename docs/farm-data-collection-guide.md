# First 100 independent check-tray photos

Obtain permission. Use anonymous farm and phone codes. Keep images and generated overlays outside Git, strip GPS without changing orientation and exclude faces, personal information and farm identifiers. Preserve an unedited private original.

1. Choose five farms if possible. Allocate farms F01–F03 to training (60 lifts), F04 to validation (20), F05 to locked test (20). At each farm target four empty lifts, five containing 1–5 prawns, five containing 6–15, four containing 16–30 and two with 31 or more. Record the observed count even when the target is missed. With only one farm, collect a pilot in a single split and reserve a new farm for testing. Never split near-duplicate bursts, animals or sessions between partitions.
2. Capture one distinct lift per row. Start 45–80 cm directly above the tray and adjust to fill most of the frame with all edges visible. Aim for 75 overhead and 25 tilted by 15–30 degrees. Include portrait and landscape shots. Use ordinary JPEG, PNG or WebP up to 12 MiB and 24 MP. Keep glare, sunlight, shade, wet mesh, debris, different tray colors, at least two phones, reflections, occasional blur and touching or partly hidden animals represented across densities. Avoid unnecessary animal handling.
3. Have two observers independently mark each visible body, including overlapping individuals separately if a distinct body can be identified. Count a visible partial animal once, exclude detached appendages and feed. Reconcile differences before running predictions. Flag ambiguous frames separately and exclude unresolved counts from scoring. Record one sample per lift, with farm, date/session code, phone, light, tray and tags.
4. If feasible, link a separate sharp, unobstructed individual photo to its tray and box ID. Keep head, gills and shell in view in diffuse light with true color. Ask a qualified reviewer for visible signs without seeing predictions. Leave unknown labels blank. Do not infer infection or treatment from appearance.
5. Copy [the schema example](farm-example.csv) to a private folder as annotations.csv. Replace all example rows. Place photos under images/ and optional per-photo JSON under boxes/. Keep labels in the displayed EXIF-oriented pixel coordinates, left/top inclusive, right/bottom exclusive. One record per prawn in array order. Draw tight boxes around the body excluding long antennae. Keep the number of boxes equal to count. Empty trays need no file. For example:

~~~json
[{"xyxy":[22,10,156,92],"category":"white_spot_indicators"},{"xyxy":[105,50,237,125]}]
~~~

Other permissible reviewed labels are no_visible_abnormality, black_gill_indicators and multiple_abnormalities. Tags use a vertical bar separator. Use overlap, blurred, rotated, wet, outdoor, reflective as applicable. Run from the repository root with the runtime dependencies installed:

~~~sh
python -m scripts.farm_eval D:/private-trays D:/private-report --split validation
python -m scripts.farm_eval D:/private-trays D:/locked-report --split test
~~~

Use the second command only after freezing model choices. Pass --models candidates/v2 for a candidate comparison. The script scores the raw detector even on low-quality frames. Counts use every selected row. AP and matching use only rows with full box references, including verified empty trays. IoU 0.50 assigns each object at most once. Green means matched, red extra, cyan missed, magenta wrong reviewed sign and yellow abstention. Check report.json for groups, frame errors, overlays and matched crop outcomes. Overlays contain private photo content. Check exact duplicates automatically and review resized or rotated copies manually. Lock the test manifest, reserve it from training and collect a new independent test cohort before reassigning any test image.

