---
title: AquaVision AI
emoji: 🦐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# AquaVision AI

[Open the live demo](https://karthik3540.github.io/aquavision-ai/) · [Read the evaluation](docs/evaluation.md) · [See the API](docs/api.md)

A farmer can photograph a lifted check tray, inspect numbered prawn detections and request a visual screen of each crop. Try the three-photo composite, then select an individual and upload a clearer close-up. Export the annotated JPEG and JSON report.

**Experimental.** Verify every box. Real, crowded farm trays have not been validated. A visual screen cannot confirm or rule out infection. An uncertain result stays unassessed. The standalone close-up mode expects one whole prawn and cannot reliably reject other subjects.

<img src="docs/mobile.png" width="210" alt="Mobile upload and photography guide"> <img src="docs/results.png" width="630" alt="Interactive result for a composite of three specimen photos">

## How it works

~~~mermaid
flowchart LR
  A[Camera or upload] --> B[Validate and orient]
  B --> C[Center CNN and NMS]
  C --> D[Count and pad crops]
  D --> E[Check size, blur and overlap]
  E --> F[EfficientNet-B0 or abstain]
  F --> G[Inspect, reassess and download]
~~~

The public React, TypeScript, Tailwind and Vite client runs ONNX Runtime Web on the device. It needs an initial download of model and runtime files. A separate FastAPI service uses Pillow, NumPy, OpenCV and ONNX Runtime in the Docker and local builds. It processes photos transiently. No account, cloud inference API, database or GPU required.

## Run locally

~~~sh
git clone https://github.com/karthik3540/aquavision-ai.git
cd aquavision-ai
docker compose up --build
~~~

Open [the local UI](http://localhost:7860) or [Swagger](http://localhost:7860/docs). Use the HTTPS demo on a phone. The capture button requests the rear camera through the system file picker where supported.

### Windows PowerShell without Docker

Use Python 3.14, Node 22.14 or newer and npm. From the repository root:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
npm --prefix frontend ci --legacy-peer-deps
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 7860
~~~

On Linux use .venv/bin/python instead. For UI development run npm --prefix frontend run dev with the API running on port 7860. The dev server proxies the API and samples.

## Models and evidence

Both [ONNX models](models/manifest.json) are included. Run python scripts/download_models.py to verify or restore missing weights. The detector is an original CPU-trained CNN using 24 individual Pacific white shrimp for synthetic scene generation. The screening model uses frozen EfficientNet-B0 features and a head trained on 820 grouped photos out of 1,149.

|Test|Measured result|Main limitation|
|---|---|---|
|20 single-prawn photos|72.7% precision, 80% recall, 0.10 count MAE|18 exact counts, no true tray test|
|165 individual shrimp photos|67.9% raw accuracy, 0.664 macro F1|129 abstentions, 34 correct among 36 accepted|

See [sources](docs/resource-research.md), [attribution](THIRD_PARTY_NOTICES.md), [training and data preparation](docs/training.md), [deployment](docs/deployment.md) and [remaining checks](TASKS.md). The [detection](notebooks/detection_training.ipynb) and [screening](notebooks/health_training.ipynb) notebooks are provided for Colab.

## Tests

With the project Python environment active and the UI built:

~~~sh
python -m pip install -r backend/requirements-test.txt
python -m pytest tests
npm --prefix frontend test
npm --prefix frontend run test:browser
node frontend/tests/live.mjs
~~~

The last two commands require Chrome. The first browser test uses isolated API fixtures. The live test submits two public samples through the real UI, checks reassessment and reads the downloaded report. Pass http://127.0.0.1:7860/ as its argument to exercise a running local API instead.


## Phase 2 research branch

[Model comparison](docs/model-comparison-v2.md) · [Source audit](docs/dataset-research-v2.md) · [Dataset checks](docs/dataset-quality-v2.md) · [First 100 tray photographs](docs/farm-data-collection-guide.md)

The live site remains on v1. Candidates in candidates/v2 are for evaluation only. The rotation ensemble improved simulated high-density counting but regressed on original single-prawn photographs. The screening candidate rejected more photos. No model has been validated on a real tray set.

[Open detection v2 in Colab](https://colab.research.google.com/github/karthik3540/aquavision-ai/blob/feature/model-improvements-v2/notebooks/AquaVision_Detection_Training_V2.ipynb) · [Open screening v2 in Colab](https://colab.research.google.com/github/karthik3540/aquavision-ai/blob/feature/model-improvements-v2/notebooks/AquaVision_Health_Training_V2.ipynb)

Local training used Python 3.14, PyTorch CPU and ONNX Runtime. Use requirements-training.txt in an isolated training environment. The notebooks have not been executed in hosted Colab. Their scripts ran locally. Public tests contain no user photographs. Keep local runs, reports, archives and credentials outside Git.
