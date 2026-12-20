FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --legacy-peer-deps
COPY frontend/ .
RUN npm run build

FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY ml ml
COPY models models
COPY samples samples
COPY --from=ui /ui/dist frontend/dist
USER 1000:1000
EXPOSE 7860
CMD ["python","-m","uvicorn","backend.app.main:app","--host","0.0.0.0","--port","7860"]
