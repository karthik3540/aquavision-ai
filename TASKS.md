# Verification record

- [x] Public GitHub repository and tested HTTPS GitHub Pages demo
- [x] Resource audit, contracts and separate model availability
- [x] CPU training, ONNX exports, validation and held-out tests
- [x] Real uploads, quality gates, crops, interactive results, close-up reassessment and downloads
- [x] 17 Python tests, 3 frontend tests, Chrome fixture and real inference workflows
- [x] Docker image, container startup and sample inference on GitHub-hosted Linux
- [x] Documentation, provenance, training scripts and two notebooks
- [ ] Physical Android and iPhone camera tests. Browser picker and fallback tested in desktop Chrome only
- [ ] Independent testing on real occupied and empty check trays. Obtain permitted photos, masks or boxes and expert-reviewed crop labels grouped by farm and capture session
- [ ] Improve rejection rate and test for background shortcuts before field use
- [ ] Hosted Colab execution. Local CPU training completed
- [ ] Local Docker Desktop restart after host WSL timeout. Use the local Python build meanwhile


## Phase 2
- [x] Preserve v1 tag and create independent candidate registry
- [x] Reproduce both original test benchmarks and export CPU-trained alternatives
- [x] Compare real and simulated performance separately, including rotated and overlapping arrangements
- [x] Exercise both model pairs in Chrome and compare Python predictions
- [x] Add local count-only, box and visible-sign evaluation and sample annotation CSV
- [ ] Acquire authorized Roboflow COCO export and visually review entity and overlap labels
- [ ] Verify both notebooks on a fresh hosted Colab runtime
- [ ] Require independent raw tray validation before promotion
