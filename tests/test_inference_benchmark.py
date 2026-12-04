
"""Tests for inference efficiency benchmarking."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys

import pytest
import torch

from scripts import benchmark_inference as benchmark
from slm.config import ModelConfig
from slm.model import CausalSLM


@pytest.fixture
def tiny_model() -> CausalSLM:
    """Create a small model for inference tests."""
    config = ModelConfig(
        block_size=16,
        d_model=32,
        d_ffn=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        max_positional_embed=16,
        rmsnorm_eps=1e-6,
        rope_theta=10000.0,
        dropout=0.0,
        vocab_size=16,
        activation="silu",
        pad_token_id=0,
        tie_word_embeddings=True,
    )

    return CausalSLM(config).eval()

def test_load_model(tiny_model, tmp_path):
    """Check that model configuration and weights are restored."""
    checkpoint_path = tmp_path / "model.pt"

    torch.save(
        {
            "model_config": asdict(tiny_model.config),
            "model": tiny_model.state_dict(),
        },
        checkpoint_path,
    )

    loaded_model = benchmark.load_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert loaded_model.config == tiny_model.config
    assert not loaded_model.training

    for name, parameter in tiny_model.state_dict().items():
        torch.testing.assert_close(
            loaded_model.state_dict()[name],
            parameter,
            rtol=0,
            atol=0,
        )

def test_benchmark_prefill(tiny_model):
    """Check prefill token counting and performance metrics."""
    input_ids = torch.tensor([
        [1, 2, 3, 4],
        [4, 3, 2, 1],
    ])

    result = benchmark.benchmark_prefill(
        tiny_model,
        input_ids,
        warmup=1,
        repeats=2,
    )

    assert result["batch_size"] == 2
    assert result["prompt_length"] == 4
    assert result["input_tokens"] == 8

    assert result["prefill_latency_ms"] > 0
    assert result["prefill_tokens_per_second"] > 0

    expected_throughput = (
        8 / (result["prefill_latency_ms"] / 1000)
    )

    assert result["prefill_tokens_per_second"] == pytest.approx(
        expected_throughput
    )

    assert result["peak_cuda_memory_bytes"] is None

def test_prefill_median_latency(tiny_model, monkeypatch):
    """Check median timing using controlled timer values."""
    timestamps = iter([
        10.0, 10.002,
        20.0, 20.004,
    ])

    monkeypatch.setattr(
        benchmark,
        "time",
        SimpleNamespace(
            perf_counter=lambda: next(timestamps)
        ),
    )

    input_ids = torch.tensor([[1, 2, 3, 4]])

    result = benchmark.benchmark_prefill(
        tiny_model,
        input_ids,
        warmup=0,
        repeats=2,
    )

    assert result["prefill_latency_ms"] == pytest.approx(3.0)

    assert result["prefill_tokens_per_second"] == pytest.approx(
        4 / 0.003
    )

def test_benchmark_decoding(tiny_model):
    """Check decoding token counting and performance metrics."""
    input_ids = torch.tensor([
        [1, 2, 3, 4],
        [4, 3, 2, 1],
    ])

    result = benchmark.benchmark_decoding(
        tiny_model,
        input_ids,
        max_new_tokens=8,
        warmup=1,
        repeats=2,
    )

    assert result["batch_size"] == 2
    assert result["prompt_length"] == 4
    assert result["max_new_tokens"] == 8

    assert result["decoding_steps"] == 7
    assert result["output_tokens"] == 14

    assert result["decoding_total_time_ms"] > 0
    assert result["decoding_latency_ms_per_token"] > 0
    assert result["decoding_tokens_per_second"] > 0

    expected_latency = (
        result["decoding_total_time_ms"] / 7
    )

    expected_throughput = (
        14 / (result["decoding_total_time_ms"] / 1000)
    )

    assert result["decoding_latency_ms_per_token"] == pytest.approx(
        expected_latency
    )

    assert result["decoding_tokens_per_second"] == pytest.approx(
        expected_throughput
    )

    assert result["peak_cuda_memory_bytes"] is None

def test_decoding_excludes_first_token(tiny_model, monkeypatch):
    """Check that generation is split into prefill and decoding."""
    calls = []
    original_generate = tiny_model.generate

    def tracked_generate(input_ids, **kwargs):
        calls.append(
            (input_ids.shape[1], kwargs["max_new_tokens"])
        )
        return original_generate(input_ids, **kwargs)

    monkeypatch.setattr(
        tiny_model,
        "generate",
        tracked_generate,
    )

    benchmark.benchmark_decoding(
        tiny_model,
        torch.tensor([[1, 2, 3, 4]]),
        max_new_tokens=8,
        warmup=0,
        repeats=1,
    )

    assert calls == [
        (4, 1),
        (5, 7),
    ]

def test_prefill_invalid_repeats(tiny_model):
    input_ids = torch.tensor([[1, 2, 3, 4]])

    with pytest.raises(ValueError):
        benchmark.benchmark_prefill(
            tiny_model,
            input_ids,
            repeats=0,
        )


def test_decoding_invalid_new_tokens(tiny_model):
    input_ids = torch.tensor([[1, 2, 3, 4]])

    with pytest.raises(ValueError):
        benchmark.benchmark_decoding(
            tiny_model,
            input_ids,
            max_new_tokens=1,
        )

def test_cpu_memory_measurement():
    """CUDA memory is not applicable on CPU."""

    def unexpected_operation():
        pytest.fail("CUDA memory operation should not run on CPU")

    result = benchmark.measure_peak_cuda_memory(
        torch.device("cpu"),
        unexpected_operation,
    )

    assert result is None


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU is unavailable",
)
def test_cuda_memory_measurement(tiny_model):
    """Check CUDA inference and peak memory reporting."""
    device = torch.device("cuda")
    model = tiny_model.to(device)

    input_ids = torch.tensor(
        [[1, 2, 3, 4]],
        device=device,
    )

    prefill = benchmark.benchmark_prefill(
        model,
        input_ids,
        warmup=1,
        repeats=2,
    )

    decoding = benchmark.benchmark_decoding(
        model,
        input_ids,
        max_new_tokens=4,
        warmup=1,
        repeats=2,
    )

    assert prefill["peak_cuda_memory_bytes"] > 0
    assert decoding["peak_cuda_memory_bytes"] > 0
    assert prefill["prefill_latency_ms"] > 0
    assert decoding["decoding_latency_ms_per_token"] > 0

def test_cli_saves_results(tiny_model, tmp_path):
    """Check that the CLI creates a valid JSON report."""
    checkpoint_path = tmp_path / "model.pt"
    output_path = tmp_path / "results.json"

    torch.save(
        {
            "model_config": asdict(tiny_model.config),
            "model": tiny_model.state_dict(),
        },
        checkpoint_path,
    )

    project_root = Path(__file__).resolve().parents[1]

    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts/benchmark_inference.py"),
            "--checkpoint", str(checkpoint_path),
            "--device", "cpu",
            "--batch-sizes", "1",
            "--prompt-lengths", "4",
            "--max-new-tokens", "4",
            "--warmup", "0",
            "--repeats", "2",
            "--output", str(output_path),
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )

    assert output_path.exists()

    report = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert report["device"] == "cpu"
    assert report["kv_cache"] is False
    assert len(report["results"]) == 1

    result = report["results"][0]

    assert result["prefill"]["input_tokens"] == 4
    assert result["decoding"]["output_tokens"] == 3
    assert result["prefill"]["peak_cuda_memory_bytes"] is None
