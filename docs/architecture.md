# InferKit Architecture

## Overview

InferKit is a lightweight ML inference gateway that sits between your application and GPU hardware. It provides a REST API for loading models, running inference, and monitoring GPU resources.

## Components

### 1. FastAPI Router (`src/api/`)
- RESTful endpoints for model management and inference
- API key authentication with rate limiting
- Pydantic request/response validation

### 2. Inference Engine (`src/core/engine.py`)
- Manages GPU memory allocation
- Handles model loading/unloading lifecycle
- Executes batched inference on GPU
- Supports ROCm (AMD) and CUDA (NVIDIA)

### 3. Dynamic Batcher (`src/core/batcher.py`)
- Collects individual requests into batches
- Two triggers: max batch size OR timeout
- Maximizes GPU throughput without sacrificing latency

### 4. GPU Scheduler (`src/core/scheduler.py`)
- Routes requests to optimal GPU device
- Strategies: affinity, least-loaded, most-free, round-robin
- VRAM-aware scheduling

### 5. Model Loader (`src/models/loader.py`)
- Supports torchvision, HuggingFace, and custom models
- Handles precision conversion (bf16, fp16, fp32)
- Automatic device placement

## Request Flow

```
Client Request
    ↓
FastAPI Router (auth check, validation)
    ↓
Dynamic Batcher (collect requests)
    ↓
GPU Scheduler (select device)
    ↓
Inference Engine (execute on GPU)
    ↓
Response (post-process, return)
```

## ROCm Optimization

InferKit is optimized for AMD Instinct GPUs:

1. **Environment setup**: Auto-configures `HIP_VISIBLE_DEVICES`, `PYTORCH_ROCM_ARCH`
2. **Mixed precision**: Default bf16 for MI250X/MI300X
3. **Memory management**: VRAM-aware scheduling across multiple GPUs
4. **Batch processing**: Dynamic batching maximizes GPU utilization

## Monitoring

Prometheus metrics exposed at `/metrics`:
- `inferkit_requests_total` — total inference requests
- `inferkit_latency_seconds` — request latency histogram
- `inferkit_gpu_utilization` — GPU utilization gauge
- `inferkit_batch_size` — batch size histogram
- `inferkit_queue_depth` — current queue depth
