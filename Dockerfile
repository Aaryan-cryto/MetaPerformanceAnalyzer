# Build:  docker build -t mpa .            (add --build-arg EXTRAS=boosting,postgres,torch for PyTorch)
# Run:    see DEPLOYMENT_GUIDE.md or compose.yaml. MPA_API_TOKEN is required.
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json web/.npmrc ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
ARG EXTRAS=boosting,postgres
# libgomp1: OpenMP runtime needed by LightGBM and XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY mpa/ mpa/
RUN pip install --no-cache-dir ".[${EXTRAS}]" && rm -rf mpa build
COPY --from=web /web/dist web/
RUN useradd --create-home --uid 10001 mpa && install -d -o mpa -g mpa /data
USER mpa
ENV MPA_HOME=/data MPA_MODE=hosted MPA_HOST=0.0.0.0 PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/api/v1/system/health', timeout=4)"]
CMD ["mpa", "serve", "--static", "/app/web"]
