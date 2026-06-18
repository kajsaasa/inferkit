"""
Tests for GPU inference engine.
"""

import pytest


def test_gpu_detection():
    """Test GPU detection returns valid info."""
    from src.utils.gpu import get_all_gpus, detect_vendor

    vendor = detect_vendor()
    assert vendor in ["amd", "nvidia", "unknown"]


def test_model_loader_torchvision():
    """Test loading a torchvision model."""
    from src.models.loader import ModelLoader

    model = ModelLoader.load("torchvision://resnet18", weights=None)
    assert model is not None
    assert hasattr(model, "forward")


def test_scheduler_strategies():
    """Test scheduler accepts valid strategies."""
    from src.core.scheduler import GPUScheduler

    for strategy in ["least_loaded", "most_free", "round_robin", "affinity"]:
        s = GPUScheduler(strategy=strategy)
        assert s.strategy == strategy
