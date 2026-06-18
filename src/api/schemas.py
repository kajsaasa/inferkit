"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Any


class LoadModelRequest(BaseModel):
    model_id: str = Field(..., description="Unique model identifier")
    model_path: str = Field(..., description="Model source (torchvision://, huggingface://, /path/to/file)")
    device: str = Field("auto", description="Target device (auto, cpu, cuda:0, etc.)")
    precision: str = Field("bf16", description="Inference precision (bf16, fp16, fp32)")
    max_batch_size: int = Field(32, ge=1, le=256, description="Maximum batch size")


class LoadModelResponse(BaseModel):
    model_id: str
    device: str
    precision: str
    vram_mb: float
    max_batch_size: int
    message: str = "Model loaded successfully"


class UnloadModelResponse(BaseModel):
    model_id: str
    message: str = "Model unloaded"


class ModelInfo(BaseModel):
    model_id: str
    device: str
    precision: str
    vram_mb: float
    max_batch_size: int
    total_inferences: int
    avg_latency_ms: float


class ModelListResponse(BaseModel):
    models: list[ModelInfo]
    count: int


class InferRequest(BaseModel):
    input: Any = Field(..., description="Input data (tensor, text, or base64 image)")
    parameters: dict = Field(default_factory=dict, description="Additional inference parameters")


class InferResponse(BaseModel):
    request_id: str
    model_id: str
    result: Any
    latency_ms: float
    batch_size: int


class GPUStatus(BaseModel):
    device_id: int
    name: str
    vendor: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    utilization_pct: float
    temperature_c: int


class GPUStatusResponse(BaseModel):
    gpus: list[GPUStatus]
    count: int


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    uptime_seconds: float
    models_loaded: int
    total_inferences: int


class ErrorDetail(BaseModel):
    error: str
    detail: str | None = None
