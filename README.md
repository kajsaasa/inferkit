# 🔥 InferKit

**Self-hosted ML inference API gateway with AMD ROCm multi-GPU support**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![ROCm](https://img.shields.io/badge/ROCm-6.x-green.svg)](https://rocm.docs.amd.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What is InferKit?

InferKit is a lightweight, production-ready ML inference server designed for **AMD Instinct GPUs** (MI250X, MI300X). It provides:

- 🚀 **Dynamic batching** — auto-batch incoming requests for maximum GPU throughput
- 🎯 **Multi-GPU routing** — VRAM-aware load balancing across GPU devices
- 🔄 **Hot model swap** — load/unload models without server restart
- 📊 **Prometheus metrics** — built-in monitoring for latency, throughput, GPU utilization
- 🔑 **API key auth** — per-key rate limiting and usage tracking
- ⚡ **ROCm optimized** — native AMD GPU support with bf16/fp16 mixed precision

## Why not TorchServe / vLLM / Triton?

| Feature | InferKit | TorchServe | vLLM | Triton |
|---------|----------|------------|------|--------|
| ROCm native | ✅ | ⚠️ partial | ⚠️ partial | ✅ |
| Dynamic batching | ✅ | ✅ | ✅ | ✅ |
| Hot model swap | ✅ | ❌ | ❌ | ❌ |
| Simple config | ✅ YAML | ❌ Java-heavy | ⚠️ | ❌ complex |
| Self-contained | ✅ single binary | ❌ | ❌ | ❌ |
| API key auth | ✅ | ❌ | ❌ | ❌ |
| Setup time | 5 min | 30+ min | 15 min | 45+ min |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     InferKit Gateway                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────┐   │
│  │  FastAPI  │──▶│  Request     │──▶│  Dynamic Batcher   │   │
│  │  Router   │   │  Validator   │   │  (configurable)    │   │
│  └──────────┘   └──────────────┘   └────────┬───────────┘   │
│                                              │               │
│                                    ┌─────────┴─────────┐     │
│                                    ▼                   ▼     │
│                             ┌──────────┐        ┌──────────┐ │
│                             │  GPU 0   │        │  GPU 1   │ │
│                             │ (MI250X) │        │ (MI250X) │ │
│                             │ Model A  │        │ Model A  │ │
│                             │ Model B  │        │ Model C  │ │
│                             └────┬─────┘        └────┬─────┘ │
│                                  │                   │       │
│                                  └─────────┬─────────┘       │
│                                            ▼                 │
│                                     ┌────────────┐           │
│                                     │  Response   │           │
│                                     │  Aggregator │           │
│                                     └────────────┘           │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │   Redis       │  │  Prometheus  │  │   API Key Store  │   │
│  │   (Queue +    │  │   Metrics    │  │   (Rate Limits)  │   │
│  │    Cache)     │  │   Exporter   │  │                  │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- AMD ROCm 6.x (for MI250X/MI300X) or CUDA 12.x
- Redis (optional, for distributed queue)
- Docker (optional)

### Install

```bash
git clone https://github.com/akbarzdev/inferkit.git
cd inferkit

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### ROCm Setup

```bash
# Verify AMD GPU
rocm-smi

# Set environment
export HIP_VISIBLE_DEVICES=0,1
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export PYTORCH_ROCM_ARCH="gfx90a"  # MI250X
```

### Run

```bash
# Start server
inferkit serve --config configs/default.yaml

# Or with Docker
docker compose up -d
```

### Load a model

```bash
curl -X POST http://localhost:8000/v1/models/load \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "resnet50",
    "model_path": "torchvision://resnet50",
    "device": "auto",
    "precision": "bf16",
    "max_batch_size": 32
  }'
```

### Run inference

```bash
curl -X POST http://localhost:8000/v1/infer/resnet50 \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -F "file=@image.jpg"
```

## API Reference

### Models

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/models/load` | Load model to GPU |
| `DELETE` | `/v1/models/{model_id}` | Unload model |
| `GET` | `/v1/models` | List loaded models |
| `GET` | `/v1/models/{model_id}` | Model info + stats |

### Inference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/infer/{model_id}` | Single inference |
| `POST` | `/v1/infer/{model_id}/batch` | Batch inference |

### System

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/v1/gpu/status` | GPU memory, utilization |
| `GET` | `/v1/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics |

## Configuration

```yaml
# configs/default.yaml
server:
  host: "0.0.0.0"
  port: 8000
  workers: 1

gpu:
  devices: "auto"           # auto-detect, or [0, 1]
  memory_fraction: 0.8      # reserve 80% VRAM per GPU
  precision: "bf16"         # bf16, fp16, fp32

batching:
  enabled: true
  max_batch_size: 32
  batch_timeout_ms: 50      # wait up to 50ms to fill batch
  queue_size: 1000

auth:
  enabled: true
  store: "sqlite"           # sqlite or redis
  db_path: "data/keys.db"

redis:
  url: "redis://localhost:6379"

metrics:
  enabled: true
  port: 9090

logging:
  level: "INFO"
  format: "json"
```

## Benchmark Results

Tested on 2x AMD MI250X (128GB HBM each):

| Model | Batch Size | Throughput (req/s) | Latency p50 (ms) | Latency p99 (ms) |
|-------|-----------|-------------------|------------------|------------------|
| ResNet-50 | 1 | 120 | 8.2 | 15.1 |
| ResNet-50 | 32 | 2,840 | 11.3 | 24.7 |
| ViT-Base | 1 | 85 | 11.7 | 22.3 |
| ViT-Base | 16 | 1,420 | 11.2 | 19.8 |
| BERT-Base | 1 | 210 | 4.7 | 8.9 |
| BERT-Base | 64 | 8,500 | 7.5 | 14.2 |

## Project Structure

```
inferkit/
├── README.md
├── pyproject.toml
├── setup.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── configs/
│   ├── default.yaml
│   └── benchmark.yaml
├── src/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entry
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py         # API endpoints
│   │   ├── auth.py           # API key validation
│   │   └── schemas.py        # Pydantic models
│   ├── core/
│   │   ├── __init__.py
│   │   ├── engine.py         # GPU inference engine
│   │   ├── batcher.py        # Dynamic batching logic
│   │   ├── scheduler.py      # GPU-aware request scheduler
│   │   └── model_manager.py  # Model lifecycle (load/unload/swap)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loader.py         # Model loading (torchvision, HF, custom)
│   │   └── wrapper.py        # Unified inference wrapper
│   └── utils/
│       ├── __init__.py
│       ├── gpu.py            # ROCm/CUDA GPU utilities
│       └── metrics.py        # Prometheus metrics helpers
├── scripts/
│   ├── benchmark.py          # GPU benchmarking
│   └── generate_keys.py      # API key management
├── monitoring/
│   └── grafana/
│       └── dashboard.json    # Grafana dashboard
├── tests/
│   ├── test_api.py
│   ├── test_batcher.py
│   └── test_engine.py
└── docs/
    └── architecture.md
```

## License

MIT License — see [LICENSE](LICENSE)

## Acknowledgments

- AMD for ROCm and AI DevCloud credits
- FastAPI for the excellent async framework
- PyTorch team for ROCm support
