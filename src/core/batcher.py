"""
Dynamic batching engine for GPU inference.

Collects individual requests into batches to maximize GPU throughput.
Configurable max batch size and timeout to balance latency vs throughput.
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """Single inference request waiting to be batched."""
    request_id: str
    model_id: str
    payload: Any
    future: asyncio.Future
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class BatchMetrics:
    """Metrics for a completed batch."""
    batch_size: int
    queue_time_ms: float
    inference_time_ms: float
    total_time_ms: float


class DynamicBatcher:
    """
    Collects incoming inference requests and batches them for GPU execution.

    Two trigger conditions (whichever comes first):
    1. max_batch_size reached
    2. batch_timeout_ms elapsed since first request in batch

    Args:
        max_batch_size: maximum requests per batch
        batch_timeout_ms: max wait time before dispatching partial batch
        queue_size: maximum queued requests before backpressure
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        batch_timeout_ms: float = 50.0,
        queue_size: int = 1000,
    ):
        self.max_batch_size = max_batch_size
        self.batch_timeout_ms = batch_timeout_ms / 1000.0  # convert to seconds
        self.queue_size = queue_size

        self._queue: asyncio.Queue[InferenceRequest] = asyncio.Queue(maxsize=queue_size)
        self._running = False
        self._process_task: asyncio.Task | None = None

        # Stats
        self.total_requests = 0
        self.total_batches = 0
        self.total_inference_time_ms = 0.0

    async def submit(self, request: InferenceRequest) -> Any:
        """Submit a request and wait for the result."""
        await self._queue.put(request)
        self.total_requests += 1
        return await request.future

    async def start(self, inference_fn):
        """Start the batching loop. inference_fn handles batched execution."""
        self._running = True
        self._inference_fn = inference_fn
        self._process_task = asyncio.create_task(self._batch_loop())
        logger.info(f"Batcher started: max_batch={self.max_batch_size}, timeout={self.batch_timeout_ms*1000:.0f}ms")

    async def stop(self):
        """Gracefully stop the batching loop."""
        self._running = False
        if self._process_task:
            self._process_task.cancel()
            try:
                await self._process_task
            except asyncio.CancelledError:
                pass

    async def _batch_loop(self):
        """Main loop: collect requests and dispatch batches."""
        while self._running:
            batch: list[InferenceRequest] = []

            try:
                # Wait for first request
                first = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                batch.append(first)
                batch_start = time.monotonic()

                # Collect more requests until batch full or timeout
                while len(batch) < self.max_batch_size:
                    elapsed = time.monotonic() - batch_start
                    remaining = self.batch_timeout_ms - elapsed
                    if remaining <= 0:
                        break

                    try:
                        req = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                        batch.append(req)
                    except asyncio.TimeoutError:
                        break

                # Execute batch
                if batch:
                    await self._execute_batch(batch)

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Batch loop error: {e}")
                # Resolve pending futures with error
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(e)

    async def _execute_batch(self, batch: list[InferenceRequest]):
        """Execute a batch of requests through the inference function."""
        batch_size = len(batch)
        queue_time_ms = (time.monotonic() - batch[0].created_at) * 1000

        try:
            payloads = [req.payload for req in batch]
            start = time.monotonic()
            results = await self._inference_fn(batch[0].model_id, payloads)
            inference_time_ms = (time.monotonic() - start) * 1000

            # Resolve each request's future
            for req, result in zip(batch, results):
                if not req.future.done():
                    req.future.set_result(result)

            # Update stats
            self.total_batches += 1
            self.total_inference_time_ms += inference_time_ms

            logger.debug(
                f"Batch {batch_size} requests: "
                f"queue={queue_time_ms:.1f}ms, "
                f"inference={inference_time_ms:.1f}ms"
            )

        except Exception as e:
            logger.error(f"Batch execution failed: {e}")
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(e)

    @property
    def stats(self) -> dict:
        return {
            "queue_depth": self._queue.qsize(),
            "total_requests": self.total_requests,
            "total_batches": self.total_batches,
            "avg_batch_size": self.total_requests / max(self.total_batches, 1),
            "total_inference_time_ms": self.total_inference_time_ms,
        }
