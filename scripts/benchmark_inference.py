"""Benchmark inference efficiency of CausalSLM."""

from pathlib import Path
import time
from statistics import median
import argparse
import json
import platform
from dataclasses import asdict

import torch
from slm.config import ModelConfig
from slm.model import CausalSLM
from collections.abc import Callable


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> CausalSLM:
    """Load a trained model from a checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = ModelConfig(**checkpoint["model_config"])

    model = CausalSLM(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model
def synchronize(device: torch.device) -> None:
    """Wait for CUDA operations to finish."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def measure_peak_cuda_memory(
    device: torch.device,
    operation: Callable[[], object],
) -> int | None:
    """Measure peak allocated CUDA memory for an operation.

    Returns the peak memory in bytes, or None for CPU.
    """
    if device.type != "cuda":
        return None

    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        operation()

    synchronize(device)

    return torch.cuda.max_memory_allocated(device)


def benchmark_prefill(
    model: CausalSLM,
    input_ids: torch.Tensor,
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, int | float | None]:
    """Measure prefill latency and token throughput.

    Args:
        model: The language model to benchmark.
        input_ids: Input token IDs of shape (batch, sequence).
        warmup: Number of untimed warm-up iterations.
        repeats: Number of measured iterations.

    Returns:
        Prefill latency and throughput statistics.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid warmup or repeats")

    device = input_ids.device
    batch_size, prompt_length = input_ids.shape

    model.eval()
    timings = []

    with torch.inference_mode():

        # 1. Warm-up
        for _ in range(warmup):
            model(input_ids)

        synchronize(device)

        # 2. Measure forward-pass latency
        for _ in range(repeats):
            synchronize(device)

            start = time.perf_counter()

            model(input_ids)

            synchronize(device)
            end = time.perf_counter()

            timings.append(end - start)

    median_latency = median(timings)
    num_tokens = batch_size * prompt_length

    peak_memory = measure_peak_cuda_memory(
        device,
        lambda: model(input_ids),
    )

    return {
        "batch_size": batch_size,
        "prompt_length": prompt_length,
        "input_tokens": num_tokens,
        "prefill_latency_ms": median_latency * 1000,
        "prefill_tokens_per_second": num_tokens / median_latency,
        "peak_cuda_memory_bytes": peak_memory,
    }



def benchmark_decoding(
    model: CausalSLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 8,
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, int | float | None]:
    """Measure decoding latency and output token throughput.

    The first generated token is excluded from decoding
    timing. This benchmark uses the existing generation
    method without KV caching.

    Args:
        model: The language model to benchmark.
        input_ids: Input IDs of shape (batch, sequence).
        max_new_tokens: Total number of generated tokens,
            including the first token.
        warmup: Number of untimed warm-up iterations.
        repeats: Number of measured iterations.

    Returns:
        Decoding latency and throughput statistics.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid warmup or repeats")

    if max_new_tokens < 2:
        raise ValueError("max_new_tokens must be at least 2")

    device = input_ids.device
    batch_size, prompt_length = input_ids.shape

    model.eval()
    timings = []

    # Exclude the first generated token
    decoding_steps = max_new_tokens - 1

    with torch.inference_mode():

        # 1. Warm-up
        for _ in range(warmup):
            model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                top_k=1,
                eos_token_id=None,
            )

        synchronize(device)

        # 2. Measure decoding latency
        for _ in range(repeats):

            # Prefill and first generated token (untimed)
            prefix = model.generate(
                input_ids,
                max_new_tokens=1,
                top_k=1,
                eos_token_id=None,
            )

            synchronize(device)
            start = time.perf_counter()

            # Generate the remaining tokens (timed)
            model.generate(
                prefix,
                max_new_tokens=decoding_steps,
                top_k=1,
                eos_token_id=None,
            )

            synchronize(device)
            end = time.perf_counter()

            timings.append(end - start)

    median_time = median(timings)
    output_tokens = batch_size * decoding_steps

    peak_memory = measure_peak_cuda_memory(
        device,
        lambda: model.generate(
            prefix,
            max_new_tokens=decoding_steps,
            top_k=1,
            eos_token_id=None,
        ),
    )

    return {
        "batch_size": batch_size,
        "prompt_length": prompt_length,
        "max_new_tokens": max_new_tokens,
        "decoding_steps": decoding_steps,
        "output_tokens": output_tokens,
        "decoding_total_time_ms": median_time * 1000,
        "decoding_latency_ms_per_token":
            median_time * 1000 / decoding_steps,
        "decoding_tokens_per_second":
            output_tokens / median_time,
        "peak_cuda_memory_bytes": peak_memory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark SLM inference efficiency"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/my-first-smoke/latest.pt"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4]
    )
    parser.add_argument(
        "--prompt-lengths", type=int, nargs="+", default=[4, 8]
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    device = torch.device(args.device)

    # Validate experiment settings
    if device.type not in ("cpu", "cuda"):
        parser.error("Device must be CPU or CUDA")

    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    if any(n < 1 for n in args.batch_sizes + args.prompt_lengths):
        parser.error("Batch sizes and prompt lengths must be positive")

    if args.max_new_tokens < 2:
        parser.error("At least two new tokens are required")

    if args.warmup < 0 or args.repeats < 1 or args.threads < 1:
        parser.error("Invalid warmup, repeats or threads")

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)

    model = load_model(args.checkpoint, device)

    # Avoid context cropping in this benchmark
    if max(args.prompt_lengths) + args.max_new_tokens > model.config.block_size:
        parser.error("Prompt length + new tokens exceeds block_size")

    results = []

    for batch_size in args.batch_sizes:
        for prompt_length in args.prompt_lengths:

            input_ids = torch.randint(
                low=0,
                high=model.config.vocab_size - 1,
                size=(batch_size, prompt_length),
                device=device,
                dtype=torch.long,
            )

            # Exclude the padding token
            input_ids += (
                input_ids >= model.config.pad_token_id
            ).long()

            prefill_result = benchmark_prefill(
                model,
                input_ids,
                warmup=args.warmup,
                repeats=args.repeats,
            )

            decoding_result = benchmark_decoding(
                model,
                input_ids,
                max_new_tokens=args.max_new_tokens,
                warmup=args.warmup,
                repeats=args.repeats,
            )

            result = {
                "prefill": prefill_result,
                "decoding": decoding_result,
            }

            results.append(result)

            print("=" * 50)
            print(json.dumps(result, indent=2))

    # Save experimental results
    if args.output is not None:
        args.output.parent.mkdir(
            parents=True, exist_ok=True
        )

        report = {
            "checkpoint": str(args.checkpoint),
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
            "torch_version": str(torch.__version__),
            "cpu_threads": args.threads,
            "seed": 42,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "kv_cache": False,
            "results": results,
            "model_config": asdict(model.config),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.processor() or platform.machine()
            ),
        }

        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()



