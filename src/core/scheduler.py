"""
VRAM-aware GPU scheduler for multi-GPU inference.

Routes requests to the least-loaded GPU, with support for
model affinity (prefer GPU where model is already loaded).
"""

import logging
from dataclasses import dataclass

from src.utils.gpu import get_all_gpus, GPUInfo

logger = logging.getLogger(__name__)


@dataclass
class ScheduleDecision:
    """Result of scheduling a request."""
    device_id: int
    reason: str


class GPUScheduler:
    """
    Routes inference requests to optimal GPU device.

    Strategies:
    - 'least_loaded': GPU with lowest utilization %
    - 'most_free': GPU with most free VRAM
    - 'round_robin': simple round-robin across devices
    - 'affinity': prefer GPU where model is already loaded

    Args:
        strategy: scheduling strategy name
    """

    STRATEGIES = ["least_loaded", "most_free", "round_robin", "affinity"]

    def __init__(self, strategy: str = "affinity"):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}. Choose from {self.STRATEGIES}")
        self.strategy = strategy
        self._rr_index = 0
        self._model_affinity: dict[str, int] = {}  # model_id -> device_id

    def set_affinity(self, model_id: str, device_id: int):
        """Set model-to-GPU affinity (called when model is loaded)."""
        self._model_affinity[model_id] = device_id

    def clear_affinity(self, model_id: str):
        """Remove model affinity (called when model is unloaded)."""
        self._model_affinity.pop(model_id, None)

    def schedule(self, model_id: str) -> ScheduleDecision:
        """Select the best GPU for a given model inference request."""
        gpus = get_all_gpus()
        if not gpus:
            return ScheduleDecision(device_id=0, reason="no_gpus_detected")

        if self.strategy == "affinity" and model_id in self._model_affinity:
            device_id = self._model_affinity[model_id]
            return ScheduleDecision(device_id=device_id, reason="model_affinity")

        if self.strategy == "least_loaded":
            best = min(gpus, key=lambda g: g.utilization_pct)
            return ScheduleDecision(device_id=best.device_id, reason="least_loaded")

        elif self.strategy == "most_free":
            best = max(gpus, key=lambda g: g.vram_free_mb)
            return ScheduleDecision(device_id=best.device_id, reason="most_free_vram")

        elif self.strategy == "round_robin":
            device_id = self._rr_index % len(gpus)
            self._rr_index += 1
            return ScheduleDecision(device_id=device_id, reason="round_robin")

        # Default: affinity or first GPU
        return ScheduleDecision(device_id=gpus[0].device_id, reason="default")
