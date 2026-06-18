"""
Unified inference wrapper for loaded models.

Standardizes input preprocessing and output postprocessing
across different model types (vision, NLP, custom).
"""

import torch
import numpy as np
from typing import Any
from PIL import Image


class ModelWrapper:
    """
    Wraps a model with standard pre/post processing.

    Supports:
    - Vision models (image input → classification/segmentation)
    - NLP models (tokenized text → embeddings/logits)
    - Custom (raw tensor input → raw tensor output)
    """

    def __init__(self, model_type: str = "vision", **preprocess_kwargs):
        self.model_type = model_type
        self.preprocess_kwargs = preprocess_kwargs

    def preprocess(self, raw_input: Any) -> torch.Tensor:
        """Convert raw API input to model-ready tensor."""
        if self.model_type == "vision":
            return self._preprocess_image(raw_input)
        elif self.model_type == "nlp":
            return self._preprocess_text(raw_input)
        else:
            return self._preprocess_tensor(raw_input)

    def postprocess(self, output: torch.Tensor) -> Any:
        """Convert model output to API response."""
        if self.model_type == "vision":
            return self._postprocess_vision(output)
        elif self.model_type == "nlp":
            return self._postprocess_nlp(output)
        else:
            return self._postprocess_tensor(output)

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess PIL image for vision models."""
        from torchvision import transforms

        size = self.preprocess_kwargs.get("size", 224)
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        return transform(image)

    def _preprocess_text(self, text: str) -> torch.Tensor:
        """Tokenize text for NLP models (simplified)."""
        # In production, use proper tokenizer
        return torch.tensor([ord(c) % 1000 for c in text[:512]], dtype=torch.long)

    def _preprocess_tensor(self, data: list) -> torch.Tensor:
        """Convert raw list/array to tensor."""
        return torch.tensor(data, dtype=torch.float32)

    def _postprocess_vision(self, output: torch.Tensor) -> dict:
        """Extract top-k predictions from vision model."""
        probs = torch.softmax(output, dim=-1)
        top5_probs, top5_ids = torch.topk(probs, min(5, probs.shape[-1]))
        return {
            "predictions": [
                {"class_id": int(idx), "confidence": round(float(prob), 4)}
                for prob, idx in zip(top5_probs[0], top5_ids[0])
            ]
        }

    def _postprocess_nlp(self, output: torch.Tensor) -> dict:
        """Extract NLP model outputs."""
        return {
            "embeddings": output.tolist() if output.numel() < 1000 else output.shape,
            "shape": list(output.shape),
        }

    def _postprocess_tensor(self, output: torch.Tensor) -> dict:
        """Generic tensor output."""
        return {
            "output": output.tolist() if output.numel() < 100 else {"shape": list(output.shape)},
        }
