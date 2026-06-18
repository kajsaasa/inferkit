#!/usr/bin/env python3
"""
GPU benchmarking script for InferKit.

Tests throughput and latency across different batch sizes.
"""

import argparse
import time
import json
import torch
import httpx
from concurrent.futures import ThreadPoolExecutor


def benchmark_model(
    base_url: str,
    model_id: str,
    batch_sizes: list[int],
    num_requests: int = 100,
    api_key: str = "",
) -> list[dict]:
    """Benchmark a loaded model across different batch sizes."""
    results = []

    for bs in batch_sizes:
        print(f"\nBenchmarking batch_size={bs}...")

        latencies = []
        errors = 0

        def send_request(_):
            try:
                # Create dummy input
                payload = {"input": [[0.1] * 10] * bs}
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

                start = time.monotonic()
                resp = httpx.post(
                    f"{base_url}/v1/infer/{model_id}",
                    json=payload,
                    headers=headers,
                    timeout=30,
                )
                latency = (time.monotonic() - start) * 1000

                if resp.status_code == 200:
                    latencies.append(latency)
                else:
                    errors += 1
            except Exception:
                errors += 1

        with ThreadPoolExecutor(max_workers=min(bs, 32)) as pool:
            start = time.monotonic()
            list(pool.map(send_request, range(num_requests)))
            total_time = time.monotonic() - start

        if latencies:
            latencies.sort()
            results.append({
                "batch_size": bs,
                "requests": num_requests,
                "errors": errors,
                "throughput_rps": num_requests / total_time,
                "latency_p50_ms": latencies[len(latencies) // 2],
                "latency_p95_ms": latencies[int(len(latencies) * 0.95)],
                "latency_p99_ms": latencies[int(len(latencies) * 0.99)],
                "total_time_s": round(total_time, 2),
            })
            print(f"  Throughput: {results[-1]['throughput_rps']:.1f} req/s")
            print(f"  p50: {results[-1]['latency_p50_ms']:.1f}ms, p99: {results[-1]['latency_p99_ms']:.1f}ms")
        else:
            print(f"  All {errors} requests failed!")

    return results


def main():
    parser = argparse.ArgumentParser(description="InferKit Benchmark")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    print("=" * 50)
    print("InferKit GPU Benchmark")
    print("=" * 50)

    results = benchmark_model(
        base_url=args.url,
        model_id=args.model,
        batch_sizes=args.batch_sizes,
        num_requests=args.num_requests,
        api_key=args.api_key,
    )

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
