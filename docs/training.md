# Reproducing training

The two [notebooks](../notebooks) include dependency setup, GPU checks, data preparation, training, evaluation, plots, export and download. Local training ran on CPU. Hosted Colab execution was not verified. Use a clean virtual environment, install requirements-training.txt, and work from the repository root. Keep training data outside source control.

1. Follow the [detector recipe](../ml/detection/README.md). The Python dataset loader downloads selected, pinned images, validates shapes and exact duplicates, then generates training scenes from cutouts. Use --resume with your own checkpoint.
2. Follow the [screening recipe](../ml/classification/README.md). Keep the original v3 archive intact. Specimen groups stay together across train, validation and test. Class totals in label order are 287/235/142/156 for training, 58/46/28/32 for validation and 58/47/28/32 for testing. Preserve color and do not manufacture spots. Keep feature caches specific to a single encoder and dataset.
3. Review held-out output before replacing any model. Update the checksum, version, threshold, credits and evaluation in the manifest. Test both clients before publishing.

For field studies, separate farms and sessions, hand-label every prawn including hard negatives and overlaps, and obtain independently reviewed close-ups for ambiguous signs. Preserve a locked test set. Evaluate screening separately on detected crops and on individuals. Do not infer infection from appearance.

