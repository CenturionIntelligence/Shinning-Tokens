# syntax=docker/dockerfile:1.7
# Phase 0 CUDA pilot image for the deepseek_v41 V4.10.1 Gemma-270M tokenizer pilot.
# Base: PyTorch 2.9.1 + CUDA 12.8 + cuDNN 9 runtime (linux/amd64), digest pinned.
# Digest corresponds to pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

ARG PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=30 \
    HF_HUB_ETAG_TIMEOUT=30 \
    PYTHONPATH=/opt/nebius-cuda-pilot \
    PILOT_WORK_DIR=/work/run \
    PILOT_OUTPUT_DIR=/work/run/output

WORKDIR /opt/nebius-cuda-pilot
COPY requirements.txt requirements.lock ./
RUN python -m pip install --no-cache-dir --require-hashes --requirement requirements.lock

COPY nebius_cuda_pilot ./nebius_cuda_pilot

# The pilot must never initialize JAX/TPU or mount Google Drive.
RUN python - <<'PY'
import importlib.util, sys
def absent(name):
    try:
        return importlib.util.find_spec(name) is None
    except ModuleNotFoundError:
        return True

assert absent("jax"), "JAX must not be installed in the CUDA image"
assert absent("flax"), "Flax must not be installed in the CUDA image"
assert absent("optax"), "Optax must not be installed in the CUDA image"
assert absent("gemma"), "gemma/TPU package must not be installed in the CUDA image"
assert absent("google.colab"), "google.colab must not be installed in the CUDA image"
from nebius_cuda_pilot import model, schedule, telemetry, artifacts, config, train, cli
assert "jax" not in sys.modules
print("CUDA pilot import check passed; no JAX/Flax/Colab")
PY

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin pilot \
    && mkdir -p /work /artifacts \
    && chown -R pilot:pilot /opt/nebius-cuda-pilot /work /artifacts

USER pilot
LABEL org.opencontainers.image.title="nebius-cuda-pilot" \
      org.opencontainers.image.description="V4.10.1 deepseek_v41 Gemma-270M tokenizer pilot on CUDA/PyTorch (no JAX TPU)" \
      org.opencontainers.image.version="0.1.0"

ENTRYPOINT ["python", "-m", "nebius_cuda_pilot"]
CMD ["--phase", "all"]
