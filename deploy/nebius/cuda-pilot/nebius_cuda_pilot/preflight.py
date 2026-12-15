"""Runtime preflight: CUDA visibility, no JAX/TPU initialisation, versions."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys


def module_available(name: str) -> bool:
    """Return whether a module can be resolved without importing it.

    `importlib.util.find_spec` raises ModuleNotFoundError when a dotted name's
    parent package is absent (for example "google.colab" when no `google`
    namespace is installed) and ValueError when a module has `__spec__ = None`.
    An absent optional package is a normal state here, never a startup failure.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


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
    jax_installed = module_available("jax")
    google_colab_installed = module_available("google.colab")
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
        "jax_installed": jax_installed,
        "jax_imported": "jax" in sys.modules,
        "google_colab_installed": google_colab_installed,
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
