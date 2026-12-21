# Phase 2 data and checkpoint audit

This audit revisits the [original sources](resource-research.md). Project listings alone cannot establish access, labelling completeness or performance on commercial trays. No private images went to third parties. Counts below are reported unless independently checked. Unknown fields are deliberately unresolved.

## Target sources

|Source|Count, environment and annotations|Access, licence and decision|
|---|---|---|
|[Aqua Checktray_Shrimps](https://universe.roboflow.com/aqua-epmvm/checktray_shrimps)|475 images, 1 version, detection classes entity and feed. Species unspecified. Purported check trays.|CC BY 4.0. No hosted trained model listed. Official [project API](https://api.roboflow.com/aqua-epmvm/checktray_shrimps) required an API key. The overview does not define entity. Individual identity, box tightness and overlap completeness remain unverified. Highest priority export. Excluded from training.|
|[Sem 8 AI](https://universe.roboflow.com/sem-8-ai/shrimp-and-feed-detection)|105 source images, two versions. Detection labels prawn, Prawn, 1, I and Feed. Example thumbnails show tray-like mesh but do not establish annotation quality or species.|CC BY 4.0 listing. Hosted YOLO11s /3, two models. [Project API](https://api.roboflow.com/sem-8-ai/shrimp-and-feed-detection) requires authentication. No verified exportable weights. Review every ambiguous label and possible cross-project duplicates before mixing.|
|[JALA Vannamei Shrimp](https://universe.roboflow.com/jala-apjmn/vannamei-shrimp)|414 images, seven versions, instance masks for box, round_base, side_shrimp and top_shrimp. Vannamei per title. Exact environment unverified.|CC BY 4.0 listing, YOLO11n-seg among three models. Registered download or export needed for review. Top and side views may describe the same specimen. Potential mask source after grouping.|
|[shrimpdetection segmentation](https://universe.roboflow.com/shrimpdetection/shrimp-segmentation)|132 images, instance label shrimp-DiNc. Species, capture setup and tray relevance unverified.|CC BY 4.0. Two listed models. No verified local mask export or ONNX weights. Excluded.|
|[thaiha shrimp counting](https://universe.roboflow.com/thaiha/shrimp-counting-j5era-xx2r4/dataset/1)|5,689 version images, object detection. Original specimen count, label definitions, stage and environment unverified.|CC BY 4.0 listing. Download formats include YOLO. Possible fork or augmented data. Excluded until original sources, scale and split leakage can be audited.|
|[Ramírez-Coronel et al. v2](https://doi.org/10.17632/h8tcn6ykky.2)|5,507 PNGs reported, 170 specimen entries over DB1–5, individual Pacific white shrimp at industrial and academic locations. Biometric spreadsheets, no verified whole-animal masks.|CC BY 4.0. [Pinned mirror](https://huggingface.co/datasets/DeepanSadhukhan/vannamei-shrimp-biomass-dataset/tree/0000d38824377c03318e3cb0d775a808261f8f80) first frames available locally. Used hand boxes on 33 DB2, 3 DB3, 20 DB4. More frames may improve view diversity but do not increase specimen count.|
|[ShrimpDiseaseImageBD v3](https://doi.org/10.17632/jhrtdj9txm.3)|1,149 actual single specimens/views, 2048×2048 JPEG, Bangladesh. Healthy, WSSV, BG and combined folder labels plus separate lesion annotations. Species proportions unverified.|CC BY 4.0. Downloaded and audited. No field-tray or per-image laboratory reference established. [Publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC12048804/).|
|[TigerShrimpBD](https://doi.org/10.17632/9dj4sk5d55.1)|1,001 original farm phone images, 3,574 including augmentation. Tiger shrimp, four labels healthy, white spot, black gill, yellow head.|CC BY 4.0. Mendeley listing, archive not downloaded. Different species, extra condition and no combined label. Reserve for external transfer study with augmentation families separated.|
|[Kaggle BG/WSSV notebook](https://www.kaggle.com/code/mpwolke/shrimp-disease-bg-wssv-yolo)|YOLO conversion of related DiseaseImageBD data. No independent specimen count or species mix verified.|Notebook metadata accessible, separate reuse licence unverified. Avoid double counting the same dataset.|
|[OBSEA on Zenodo](https://zenodo.org/records/14888328)|Underwater marine object labels. No verified matching prawn tray class or count.|Open listing. Unrelated capture domain, archive and redistribution terms not investigated further.|

The Figshare search returned no verifiable matching collection. Indian shrimp searches surfaced disease studies without a usable paired tray and individual dataset. [Feeding tray research](https://www.schinafish.cn/en/article/doi/10.12131/20250248) describes a relevant setting but a reusable licensed export was not verified. A [Portugal tank study](https://www.preprints.org/manuscript/202607.1749) used different acquisition hardware. Do not treat paper results as product benchmarks.

## Source and weight review

Inspected repository trees, release listings and training metadata. Did not deserialize external PyTorch files.

- [nmpstony at 5ef9f56](https://github.com/nmpstony/Shrimp-Counting-Project/tree/5ef9f563bd3711336eec1a2b6f9a773646fe197e) now verified to have a root MIT LICENSE on main, correcting the earlier uncertainty. Synthetic data, YOLOv8 masks and APGCC points. No .pt, .pth or ONNX weights in the inspected tree or release assets. Input, class mapping and browser portability for a usable trained export remain unknown.
- [Affand6331 at b31d4eb](https://github.com/Affand6331/Shrimp_Classifier/tree/b31d4ebf1225e8800e21c5182663f1a759606b6a) uses three-class Swin Tiny folds and 256 resize. No shipped fold checkpoints, release or verified licence. Missing combined class and expensive ensemble.
- [Abrar030](https://github.com/Abrar030/Shrimp-Detection-/tree/85e8ad098af7530adcaca4fd8951bd1efb997e1d) has 6,206,819-byte best.pt and last.pt. Despite the folder name, [training arguments](https://github.com/Abrar030/Shrimp-Detection-/blob/85e8ad098af7530adcaca4fd8951bd1efb997e1d/outputs/trained_model/shrimp_segmentation_lowmem3/args.yaml) specify detection, YOLOv8n, 416 pixels, 50 epochs. Referenced data/shrimp.yaml and linked MIT licence file returned 404. Training species, classes and provenance unresolved. An ONNX conversion would require trustworthy weights and a separate licence review.
- [EbonGit](https://github.com/EbonGit/Aquarium-Shrimp-Counting-System-YOLO/tree/2e8473943155363d8eca6b06bbdc87c414116b1f) ships a 6,641,485-byte model.pt, aquarium front-view Jetson TensorRT workflow with YOLOv5 guidance. Exact checkpoint input size, mapping and terms unknown. Aquarium viewpoint and inference engine are unsuitable here.
- [Hugging Face shrimp-counter-detr](https://huggingface.co/Srivamshi/shrimp-counter-detr/tree/main) lacked deployable files during the initial audit. Fresh searches did not identify a licensed ONNX tray checkpoint. The [pinned EfficientNet-B0 encoder](https://huggingface.co/onnxmodelzoo/efficientnet_b0_Opset17/tree/e85fe4e72d83bebd0dacee53869c8822a5093aec) under Apache 2.0 remains the available pretrained classifier backbone. See [credits](../THIRD_PARTY_NOTICES.md).

## Access needed

The official SDK and REST API use the same authenticated project access. No Roboflow secret was available. Prefer a private, unaugmented **COCO JSON** export with images from Aqua version 1 and optionally Sem 8 version 3. In Universe choose the version, Download Dataset, COCO JSON, then download ZIP. Keep it outside the repository. If choosing the [Python SDK](https://docs.roboflow.com/datasets) in Colab instead, store a private API key in Colab Secrets as ROBOFLOW_API_KEY. Do not paste it in a commit or chat.

~~~python
from google.colab import userdata
from roboflow import Roboflow
rf = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))
rf.workspace("aqua-epmvm").project("checktray_shrimps").version(1).download("coco", location="/content/aqua")
~~~

Only use versions your account can export at no charge. Inspect raw labels and license files before training. See [review instructions](dataset-quality-v2.md).

