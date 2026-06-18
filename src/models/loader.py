"""
Model lifecycle manager.

Handles loading from various sources (torchvision, HuggingFace, custom paths),
model warm-up, and status tracking.
"""

import logging
import torch
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Load models from various sources into memory (not yet on GPU).

    Supported sources:
    - torchvision://model_name (ImageNet pretrained)
    - huggingface://org/model-name
    - /path/to/local/model.pt
    - custom://model_class_name
    """

    @staticmethod
    def load(source: str, **kwargs) -> torch.nn.Module:
        """Load a model from source string."""
        if source.startswith("torchvision://"):
            return ModelLoader._load_torchvision(source.replace("torchvision://", ""), **kwargs)
        elif source.startswith("huggingface://"):
            return ModelLoader._load_huggingface(source.replace("huggingface://", ""), **kwargs)
        elif source.startswith("custom://"):
            return ModelLoader._load_custom(source.replace("custom://", ""), **kwargs)
        elif Path(source).exists():
            return ModelLoader._load_file(source, **kwargs)
        else:
            raise ValueError(f"Unknown model source: {source}")

    @staticmethod
    def _load_torchvision(model_name: str, **kwargs) -> torch.nn.Module:
        """Load a torchvision pretrained model."""
        import torchvision.models as models
        if not hasattr(models, model_name):
            raise ValueError(f"Unknown torchvision model: {model_name}")
        model_fn = getattr(models, model_name)
        weights = kwargs.get("weights", "DEFAULT")
        model = model_fn(weights=weights)
        logger.info(f"Loaded torchvision model: {model_name}")
        return model

    @staticmethod
    def _load_huggingface(model_name: str, **kwargs) -> torch.nn.Module:
        """Load a HuggingFace transformers model."""
        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(model_name, **kwargs)
            logger.info(f"Loaded HF model: {model_name}")
            return model
        except ImportError:
            raise ImportError("Install transformers: pip install transformers")

    @staticmethod
    def _load_file(path: str, **kwargs) -> torch.nn.Module:
        """Load model from local .pt/.pth file."""
        model = torch.load(path, map_location="cpu", **kwargs)
        if isinstance(model, dict) and "model_state_dict" in model:
            raise ValueError(
                "Checkpoint contains state_dict only. "
                "Provide model class via custom:// source."
            )
        logger.info(f"Loaded model from file: {path}")
        return model

    @staticmethod
    def _load_custom(class_name: str, **kwargs) -> torch.nn.Module:
        """Load from registered custom model classes."""
        from src.models import registry
        if class_name not in registry:
            raise ValueError(f"Unknown custom model: {class_name}. Available: {list(registry.keys())}")
        model_cls = registry[class_name]
        return model_cls(**kwargs)
