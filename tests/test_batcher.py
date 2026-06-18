"""
Tests for dynamic batcher.
"""

import pytest
import asyncio


def test_batcher_stats():
    """Test batcher stats tracking."""
    from src.core.batcher import DynamicBatcher

    batcher = DynamicBatcher(max_batch_size=8, batch_timeout_ms=50)
    stats = batcher.stats

    assert stats["total_requests"] == 0
    assert stats["total_batches"] == 0
    assert stats["queue_depth"] == 0


def test_batcher_max_size():
    """Test batcher respects max batch size."""
    from src.core.batcher import DynamicBatcher

    batcher = DynamicBatcher(max_batch_size=4, batch_timeout_ms=100)
    assert batcher.max_batch_size == 4


def test_batcher_queue_limit():
    """Test batcher queue size limit."""
    from src.core.batcher import DynamicBatcher

    batcher = DynamicBatcher(max_batch_size=8, queue_size=100)
    assert batcher._queue.maxsize == 100
