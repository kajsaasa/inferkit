"""
InferKit — FastAPI application entry point.

Usage:
    inferkit serve --config configs/default.yaml
    python -m src.main --config configs/default.yaml
"""

import argparse
import asyncio
import logging
import time
import yaml
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from src.api.routes import router, set_dependencies
from src.api.auth import AuthManager
from src.core.engine import InferenceEngine
from src.core.batcher import DynamicBatcher

logger = logging.getLogger(__name__)

app = FastAPI(
    title="InferKit",
    description="Self-hosted ML inference API gateway with AMD ROCm multi-GPU support",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def create_app(config: dict) -> FastAPI:
    """Create and configure the FastAPI application."""

    # Logging
    logging.basicConfig(
        level=getattr(logging, config.get("logging", {}).get("level", "INFO")),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # GPU Engine
    engine = InferenceEngine(
        devices=config.get("gpu", {}).get("devices"),
        memory_fraction=config.get("gpu", {}).get("memory_fraction", 0.8),
        default_precision=config.get("gpu", {}).get("precision", "bf16"),
    )

    # Dynamic Batcher
    batcher = DynamicBatcher(
        max_batch_size=config.get("batching", {}).get("max_batch_size", 32),
        batch_timeout_ms=config.get("batching", {}).get("batch_timeout_ms", 50),
        queue_size=config.get("batching", {}).get("queue_size", 1000),
    )

    # Auth
    auth_config = config.get("auth", {})
    auth = AuthManager(
        db_path=auth_config.get("db_path", "data/keys.db"),
        default_rate_limit=60,
    ) if auth_config.get("enabled", True) else None

    # Inject dependencies
    set_dependencies(engine, batcher, auth)

    # Include API routes
    app.include_router(router)

    # Prometheus metrics endpoint
    if config.get("metrics", {}).get("enabled", True):
        metrics_app = make_asgi_app()
        app.mount("/metrics", metrics_app)

    # Startup/shutdown events
    @app.on_event("startup")
    async def startup():
        await batcher.start(inference_fn=engine.infer)
        logger.info("InferKit started")
        logger.info(f"  GPUs: {len(engine.gpus)}")
        logger.info(f"  Batching: max={batcher.max_batch_size}, timeout={batcher.batch_timeout_ms*1000:.0f}ms")
        logger.info(f"  Auth: {'enabled' if auth else 'disabled'}")

    @app.on_event("shutdown")
    async def shutdown():
        await batcher.stop()
        logger.info("InferKit stopped")

    return app


def main():
    parser = argparse.ArgumentParser(description="InferKit ML Inference Server")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--host", type=str, default=None, help="Override host")
    parser.add_argument("--port", type=int, default=None, help="Override port")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    host = args.host or config.get("server", {}).get("host", "0.0.0.0")
    port = args.port or config.get("server", {}).get("port", 8000)

    # Create app
    create_app(config)

    # Run
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
