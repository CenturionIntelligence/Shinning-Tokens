"""Runtime preflight: CUDA visibility, no JAX/TPU initialisation, versions."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys


def nvidia_smi() -> str | None:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        result = subprocess.run([binary], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def preflight(device_requested: str = "auto") -> dict:
    import torch

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name = None
    capability = None
    total_memory = None
    if cuda_available and device_count:
        properties = torch.cuda.get_device_properties(0)
        device_name = properties.name
        capability = f"{properties.major}.{properties.minor}"
        total_memory = int(properties.total_memory)
    cudnn_version = None
    try:
        cudnn_version = torch.backends.cudnn.version()
    except Exception:
        pass
    jax_spec = importlib.util.find_spec("jax")
    colab_spec = importlib.util.find_spec("google.colab")
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_version,
        "cuda_available": cuda_available,
        "cuda_device_count": device_count,
        "cuda_device_name": device_name,
        "cuda_capability": capability,
        "cuda_total_memory_bytes": total_memory,
        "device_requested": device_requested,
        "jax_installed": jax_spec is not None,
        "jax_imported": "jax" in sys.modules,
        "google_colab_installed": colab_spec is not None,
        "hf_token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
        "centurion_portal_url_present": bool(os.environ.get("CENTURION_PORTAL_URL")),
        "centurion_runner_token_present": bool(
            os.environ.get("CENTURION_RUNNER_TOKEN") or os.environ.get("CENTURION_RUN_TOKEN")
        ),
        "artifact_prefix_present": bool(
            os.environ.get("CENTURION_ARTIFACT_PREFIX") or os.environ.get("PILOT_ARTIFACT_PREFIX")
        ),
        "nvidia_smi": nvidia_smi(),
        "jax_tpu_initialized": False,
    }
    return info


def require_no_jax(info: dict) -> None:
    if info.get("jax_imported"):
        raise RuntimeError("JAX was imported in the CUDA pilot process; refusing to continue.")
