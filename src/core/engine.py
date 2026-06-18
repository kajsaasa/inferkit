"""
GPU inference engine — core execution layer.

Handles model loading, VRAM management, and batched inference
across multiple AMD/NVIDIA GPUs.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import torch

from src.utils.gpu import get_all_gpus, get_best_gpu, GPUInfo, GPUVendor, setup_rocm_env

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    """Metadata for a model loaded in GPU memory."""
    model_id: str
    model: torch.nn.Module
    device: str
    precision: str
    vram_mb: int
    max_batch_size: int
    total_inferences: int = 0
    total_latency_ms: float = 0.0
    loaded_at: float = 0.0


class InferenceEngine:
    """
    Multi-GPU inference engine with ROCm support.

    Manages model lifecycle (load/unload), GPU memory allocation,
    and executes batched inference across available devices.

    Args:
        devices: GPU device IDs to use (None = auto-detect all)
        memory_fraction: fraction of VRAM to reserve per GPU (0.0-1.0)
        default_precision: default precision for loaded models
    """

    def __init__(
        self,
        devices: list[int] | None = None,
        memory_fraction: float = 0.8,
        default_precision: str = "bf16",
    ):
        self.memory_fraction = memory_fraction
        self.default_precision = default_precision

        # Setup ROCm env if AMD
        from src.utils.gpu import detect_vendor
        vendor = detect_vendor()
        if vendor == GPUVendor.AMD:
            setup_rocm_env(devices)
            logger.info("ROCm environment configured for AMD GPU")

        # Detect available GPUs
        all_gpus = get_all_gpus()
        if devices is not None:
            self.gpus = [g for g in all_gpus if g.device_id in devices]
        else:
            self.gpus = all_gpus

        if not self.gpus:
            logger.warning("No GPUs detected, falling back to CPU")
            self.devices = [torch.device("cpu")]
        else:
            self.devices = [torch.device(f"cuda:{g.device_id}") for g in self.gpus]
            logger.info(f"Found {len(self.gpus)} GPU(s): {[g.name for g in self.gpus]}")

        self._models: dict[str, LoadedModel] = {}
        self._lock = asyncio.Lock()

    async def load_model(
        self,
        model_id: str,
        model: torch.nn.Module,
        device: str = "auto",
        precision: str | None = None,
        max_batch_size: int = 32,
    ) -> LoadedModel:
        """
        Load a model to GPU memory.

        Args:
            model_id: unique model identifier
            model: PyTorch model
            device: target device ('auto', 'cpu', 'cuda:0', etc.)
            precision: inference precision (bf16, fp16, fp32)
            max_batch_size: max batch size for this model
        """
        async with self._lock:
            if model_id in self._models:
                raise ValueError(f"Model '{model_id}' already loaded. Unload first.")

            precision = precision or self.default_precision

            # Select device
            if device == "auto":
                gpu = get_best_gpu(self.gpus, min_free_mb=512)
                if gpu:
                    target = torch.device(f"cuda:{gpu.device_id}")
                else:
                    target = torch.device("cpu")
                    logger.warning("No GPU with enough VRAM, using CPU")
            else:
                target = torch.device(device)

            # Load model
            model = model.to(target)
            model.eval()

            # Apply precision
            if precision == "bf16" and target.type == "cuda":
                model = model.to(dtype=torch.bfloat16)
            elif precision == "fp16" and target.type == "cuda":
                model = model.to(dtype=torch.float16)

            # Estimate VRAM usage
            vram_mb = sum(
                p.numel() * p.element_size() for p in model.parameters()
            ) / (1024 * 1024)

            loaded = LoadedModel(
                model_id=model_id,
                model=model,
                device=str(target),
                precision=precision,
                vram_mb=vram_mb,
                max_batch_size=max_batch_size,
                loaded_at=time.time(),
            )
            self._models[model_id] = loaded

            logger.info(f"Loaded model '{model_id}' on {target} ({precision}, {vram_mb:.1f} MB)")
            return loaded

    async def unload_model(self, model_id: str):
        """Unload a model from GPU memory."""
        async with self._lock:
            if model_id not in self._models:
                raise ValueError(f"Model '{model_id}' not loaded")

            loaded = self._models.pop(model_id)
            del loaded.model
            torch.cuda.empty_cache()
            logger.info(f"Unloaded model '{model_id}'")

    async def infer(self, model_id: str, payloads: list[Any]) -> list[Any]:
        """
        Run batched inference on a loaded model.

        Args:
            model_id: model to use
            payloads: list of preprocessed input tensors

        Returns:
            list of inference results
        """
        if model_id not in self._models:
            raise ValueError(f"Model '{model_id}' not loaded")

        loaded = self._models[model_id]
        device = torch.device(loaded.device)

        start = time.monotonic()

        with torch.no_grad():
            # Stack inputs into batch
            batch_tensor = torch.stack(payloads).to(device)

            # Apply precision
            if loaded.precision == "bf16":
                batch_tensor = batch_tensor.to(dtype=torch.bfloat16)
            elif loaded.precision == "fp16":
                batch_tensor = batch_tensor.to(dtype=torch.float16)

            # Forward pass
            output = loaded.model(batch_tensor)

            # Split batch back into individual results
            results = [output[i].cpu() for i in range(output.shape[0])]

        latency_ms = (time.monotonic() - start) * 1000
        loaded.total_inferences += len(payloads)
        loaded.total_latency_ms += latency_ms

        return results

    def list_models(self) -> list[dict]:
        """List all loaded models with stats."""
        return [
            {
                "model_id": m.model_id,
                "device": m.device,
                "precision": m.precision,
                "vram_mb": round(m.vram_mb, 1),
                "max_batch_size": m.max_batch_size,
                "total_inferences": m.total_inferences,
                "avg_latency_ms": round(m.total_latency_ms / max(m.total_inferences, 1), 2),
            }
            for m in self._models.values()
        ]

    def get_gpu_status(self) -> list[dict]:
        """Get current GPU status."""
        gpus = get_all_gpus()
        return [
            {
                "device_id": g.device_id,
                "name": g.name,
                "vendor": g.vendor.value,
                "vram_total_mb": g.vram_total_mb,
                "vram_used_mb": g.vram_used_mb,
                "vram_free_mb": g.vram_free_mb,
                "utilization_pct": g.utilization_pct,
                "temperature_c": g.temperature_c,
            }
            for g in gpus
        ]
