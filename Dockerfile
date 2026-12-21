# Imagem única para CPU ou GPU NVIDIA (as rodas do PyTorch já trazem o runtime CUDA).
# GPU:  docker run --gpus all -p 7860:7860 -v $PWD/models:/app/models:ro avci-pilot
# CPU:  docker run -p 7860:7860 -v $PWD/models:/app/models:ro avci-pilot
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    AVCI_HOST=0.0.0.0 \
    AVCI_PORT=7860 \
    AVCI_MODEL_PATH=/app/models/model.pt \
    AVCI_LOG_DIR=/app/logs

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md app.py ./
COPY src ./src
COPY configs ./configs
COPY docs ./docs
RUN pip install --no-deps . \
 && useradd --create-home --uid 1000 avci \
 && mkdir -p /app/logs /app/models \
 && chown -R avci:avci /app/logs

USER avci
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1
CMD ["python", "app.py"]
