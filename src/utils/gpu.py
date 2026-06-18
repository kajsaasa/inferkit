"""
GPU utilities for ROCm/CUDA detection and management.

Abstracts away vendor-specific details so the rest of InferKit
works identically on AMD Instinct and NVIDIA GPUs.
"""

import os
import subprocess
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class GPUVendor(Enum):
    AMD = "amd"
    NVIDIA = "nvidia"
    UNKNOWN = "unknown"


@dataclass
class GPUInfo:
    device_id: int
    name: str
    vendor: GPUVendor
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    utilization_pct: float
    temperature_c: int


def detect_vendor() -> GPUVendor:
    """Auto-detect GPU vendor from system."""
    try:
        subprocess.run(["rocm-smi"], capture_output=True, check=True)
        return GPUVendor.AMD
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    try:
        subprocess.run(["nvidia-smi"], capture_output=True, check=True)
        return GPUVendor.NVIDIA
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    return GPUVendor.UNKNOWN


def get_gpus_amd() -> list[GPUInfo]:
    """Parse rocm-smi output for AMD GPU info."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--showuse", "--showtemp", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        import json
        data = json.loads(result.stdout)

        gpus = []
        for device_id, info in data.items():
            if not device_id.startswith("card"):
                continue
            gpus.append(GPUInfo(
                device_id=int(device_id.replace("card", "")),
                name=info.get("Card series", "AMD GPU"),
                vendor=GPUVendor.AMD,
                vram_total_mb=info.get("Total Memory (B)", 0) // (1024 * 1024),
                vram_used_mb=info.get("Used Memory (B)", 0) // (1024 * 1024),
                vram_free_mb=info.get("Total Memory (B)", 0) // (1024 * 1024)
                    - info.get("Used Memory (B)", 0) // (1024 * 1024),
                utilization_pct=info.get("GPU use (%)", 0.0),
                temperature_c=info.get("Temperature (Sensor edge) (C)", 0),
            ))
        return gpus
    except Exception as e:
        logger.error(f"Failed to query AMD GPUs: {e}")
        return []


def get_gpus_nvidia() -> list[GPUInfo]:
    """Parse nvidia-smi output for NVIDIA GPU info."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        gpus = []
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                gpus.append(GPUInfo(
                    device_id=int(parts[0]),
                    name=parts[1],
                    vendor=GPUVendor.NVIDIA,
                    vram_total_mb=int(parts[2]),
                    vram_used_mb=int(parts[3]),
                    vram_free_mb=int(parts[4]),
                    utilization_pct=float(parts[5]),
                    temperature_c=int(parts[6]),
                ))
        return gpus
    except Exception as e:
        logger.error(f"Failed to query NVIDIA GPUs: {e}")
        return []


def get_all_gpus() -> list[GPUInfo]:
    """Get info for all available GPUs."""
    vendor = detect_vendor()
    if vendor == GPUVendor.AMD:
        return get_gpus_amd()
    elif vendor == GPUVendor.NVIDIA:
        return get_gpus_nvidia()
    return []


def get_best_gpu(gpus: list[GPUInfo], min_free_mb: int = 0) -> GPUInfo | None:
    """Select GPU with most free VRAM that meets minimum requirement."""
    candidates = [g for g in gpus if g.vram_free_mb >= min_free_mb]
    if not candidates:
        return None
    return max(candidates, key=lambda g: g.vram_free_mb)


def setup_rocm_env(devices: list[int] | None = None):
    """Configure ROCm environment variables for optimal performance."""
    if devices is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(d) for d in devices)

    # Optimize for MI250X (gfx90a)
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx90a")
    os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
