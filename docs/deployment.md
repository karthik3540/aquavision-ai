# Deployment

[GitHub Pages](https://karthik3540.github.io/aquavision-ai/) serves a static HTTPS build. A public repository and standard GitHub-hosted Linux runner support publication without a paid inference service. The workflow builds the Vite UI with VITE_PAGES=1, packages ONNX Runtime Web 1.22, the manifest, model files and licensed samples, and deploys with GitHub Actions. Enable Pages with source GitHub Actions on a fork. The adapter reads the manifest, loads each model on demand and checks SHA-256 before inference. The first analysis can download about 28 MB. Keep the page open. Browser canvas and CPU resampling can yield slightly different scores. No photo POSTs are required in this mode.

The separate verify job builds the container with the normal API client and tests startup and multipart inference. To run locally use docker compose up --build and visit port 7860. The command publishes the local service, so restrict firewall access if using private photos.

For a server deployment, [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker) supports port 7860. [Free CPU hardware](https://huggingface.co/docs/hub/spaces-overview) can sleep when idle and disk is ephemeral. No authenticated Space was available. To deploy a separate API there, sign in, create a free CPU Docker Space, keep the Docker metadata at the top of README.md and upload the tracked tree using the Hub client. Check /health and /api/model-info after wake. This mode sends uploads to your server. Review privacy and retention before accepting farm images.

For Windows DockerDesktop/Wsl/CommandTimedOut while listing distributions, save open work, restart Windows and verify wsl --list --verbose returns before opening Docker Desktop. Use the non-Docker setup if the WSL service remains unresponsive. Avoid factory reset or distribution removal to preserve Docker data.

