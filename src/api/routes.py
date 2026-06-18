"""
API routes — FastAPI endpoint definitions.
"""

import time
import uuid
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from src.api.schemas import (
    LoadModelRequest, LoadModelResponse, UnloadModelResponse,
    ModelListResponse, InferRequest, InferResponse,
    GPUStatusResponse, HealthResponse, ErrorDetail,
)
from src.api.auth import AuthManager
from src.models.loader import ModelLoader

logger = logging.getLogger(__name__)

router = APIRouter()
security = HTTPBearer(auto_error=False)

# These get injected from main.py
_engine = None
_batcher = None
_auth: AuthManager | None = None
_start_time = time.time()


def set_dependencies(engine, batcher, auth: AuthManager):
    global _engine, _batcher, _auth
    _engine = engine
    _batcher = batcher
    _auth = auth


async def verify_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """Dependency to verify API key."""
    if _auth is None:
        return None  # Auth disabled

    if credentials is None:
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    api_key = _auth.validate(credentials.credentials)
    if api_key is None:
        raise HTTPException(status_code=401, detail="Invalid or rate-limited API key")

    return api_key


@router.post(
    "/v1/models/load",
    response_model=LoadModelResponse,
    tags=["Models"],
    summary="Load a model to GPU",
)
async def load_model(
    req: LoadModelRequest,
    _=Depends(verify_api_key),
):
    try:
        model = ModelLoader.load(req.model_path)
        loaded = await _engine.load_model(
            model_id=req.model_id,
            model=model,
            device=req.device,
            precision=req.precision,
            max_batch_size=req.max_batch_size,
        )
        return LoadModelResponse(
            model_id=loaded.model_id,
            device=loaded.device,
            precision=loaded.precision,
            vram_mb=loaded.vram_mb,
            max_batch_size=loaded.max_batch_size,
        )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@router.delete(
    "/v1/models/{model_id}",
    response_model=UnloadModelResponse,
    tags=["Models"],
    summary="Unload a model from GPU",
)
async def unload_model(model_id: str, _=Depends(verify_api_key)):
    try:
        await _engine.unload_model(model_id)
        return UnloadModelResponse(model_id=model_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get(
    "/v1/models",
    response_model=ModelListResponse,
    tags=["Models"],
    summary="List loaded models",
)
async def list_models(_=Depends(verify_api_key)):
    models = _engine.list_models()
    return ModelListResponse(models=models, count=len(models))


@router.post(
    "/v1/infer/{model_id}",
    response_model=InferResponse,
    tags=["Inference"],
    summary="Run inference on a model",
)
async def infer(
    model_id: str,
    req: InferRequest,
    _=Depends(verify_api_key),
):
    try:
        request_id = str(uuid.uuid4())
        # Submit to batcher
        import torch
        payload = torch.tensor(req.input, dtype=torch.float32)
        result = await _batcher.submit(
            __import__("src.core.batcher", fromlist=["InferenceRequest"]).InferenceRequest(
                request_id=request_id,
                model_id=model_id,
                payload=payload,
                future=__import__("asyncio").get_event_loop().create_future(),
            )
        )
        return InferResponse(
            request_id=request_id,
            model_id=model_id,
            result=result.tolist() if hasattr(result, "tolist") else result,
            latency_ms=0.0,
            batch_size=1,
        )
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/v1/gpu/status",
    response_model=GPUStatusResponse,
    tags=["System"],
    summary="Get GPU status",
)
async def gpu_status(_=Depends(verify_api_key)):
    gpus = _engine.get_gpu_status()
    return GPUStatusResponse(gpus=gpus, count=len(gpus))


@router.get(
    "/v1/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health():
    return HealthResponse(
        status="ok",
        version="0.1.0",
        uptime_seconds=time.time() - _start_time,
        models_loaded=len(_engine.list_models()),
        total_inferences=sum(m["total_inferences"] for m in _engine.list_models()),
    )
