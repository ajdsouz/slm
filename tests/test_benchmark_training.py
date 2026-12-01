"""Check benchmark accounting and isolation without claiming CUDA measurements."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_config(tmp_path: Path) -> Path:
    config = {"model": {
        "block_size": 8, "d_model": 16, "d_ffn": 32, "n_layers": 1,
        "n_heads": 2, "n_kv_heads": 2, "max_positional_embed": 8,
        "rmsnorm_eps": 1e-6, "rope_theta": 10000.0, "dropout": 0.0,
        "vocab_size": 16, "activation": "silu", "pad_token_id": 0,
        "tie_word_embeddings": True,
    }}
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(config))
    return path


def test_fixed_token_geometry() -> None:
    bench = load_script("benchmark_training")
    assert bench.accumulation_steps(8192, 8, 256) == 4
    assert bench.accumulation_steps(8192, 8, 1024) == 1
    with pytest.raises(ValueError):
        bench.accumulation_steps(8192, 16, 1024)
    with pytest.raises(ValueError):
        bench.accumulation_steps(8192, 3, 256)


def test_cuda_device_index_is_explicit() -> None:
    bench = load_script("benchmark_training")
    assert str(bench.resolve_device("cuda")) == "cuda:0"
    assert str(bench.resolve_device("cuda:1")) == "cuda:1"
    assert str(bench.resolve_device("cpu")) == "cpu"


def test_reference_scaling_calculation() -> None:
    scaling = load_script("estimate_scaling_loss")
    assert scaling.estimate_loss(20e6, 100e6)["formula_loss_not_measurement"] == pytest.approx(5.391786, abs=1e-6)
    assert scaling.estimate_loss(30e6, 100e6)["formula_loss_not_measurement"] == pytest.approx(5.219423, abs=1e-6)
    for bad in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            scaling.estimate_loss(bad, 100e6)


def test_cpu_cli_measures_same_tokens_per_update(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    output = tmp_path / "measurements"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/benchmark_training.py"),
        "--config", str(config), "--output-dir", str(output),
        "--device", "cpu", "--precision", "fp32", "--contexts", "4", "8",
        "--microbatches", "2", "--tokens-per-step", "16", "--warmup", "1",
        "--steps", "2", "--repeats", "1", "--threads", "1",
    ], check=True, capture_output=True, text=True, timeout=90)
    rows = json.loads((output / "results.json").read_text())
    assert len(rows) == 2 and all(r["status"] == "ok" for r in rows)
    for row in rows:
        assert row["microbatch"] * row["context"] * row["gradient_accumulation_steps"] == 16
        assert row["median_tokens_per_second"] == pytest.approx(32 / row["round_seconds"][0])
        assert row["peak_allocated_bytes"] is None
        assert row["gpu_utilization_mean_pct"] is None
        assert row["mode"] == "resident-synthetic"
    assert (output / "best_observed.json").is_file()
    assert (output / "results.csv").is_file()


def test_saved_token_data_mode(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    saved = datasets.DatasetDict({"train": datasets.Dataset.from_dict({"input_ids": [[1, 2, 3, 4] * 8] * 4})})
    saved.save_to_disk(str(tmp_path / "data"))
    bench = load_script("benchmark_training")
    job = {"model": json.loads(tiny_config(tmp_path).read_text())["model"],
           "threads": 1, "device": "cpu", "precision": "fp32", "microbatch": 2,
           "tokens_per_step": 32, "warmup": 1, "steps": 1, "repeats": 1,
           "data_dir": str(tmp_path / "data"), "split": "train", "eos_token_id": 9,
           "result_path": str(tmp_path / "case.json")}
    row = bench.run_case(job)
    assert row["status"] == "ok" and row["mode"] == "saved-token-data"
    assert row["data_signature"]["rows"] == 4
    assert row["median_tokens_per_second"] > 0


def test_worker_reports_oom_without_fake_measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = load_script("benchmark_training")

    def fail(job):
        raise torch.cuda.OutOfMemoryError("simulated classification test")

    monkeypatch.setattr(bench, "run_case", fail)
    job_path = tmp_path / "job.json"
    output = tmp_path / "result.json"
    job_path.write_text(json.dumps({"result_path": str(output)}))
    bench.worker(job_path)
    row = json.loads(output.read_text())
    assert row["status"] == "oom" and "median_tokens_per_second" not in row


def test_monitor_uses_samples_not_memory_fraction(tmp_path: Path) -> None:
    bench = load_script("benchmark_training")
    path = tmp_path / "gpu.csv"
    assert bench.summarize_monitor(path)["gpu_utilization_mean_pct"] is None
    path.write_text("t1, 80, 10, 3000, 100\nt2, 90, 12, 4000, 120\nt3, 100, 14, 3500, 110\n")
    row = bench.summarize_monitor(path)
    assert row["gpu_utilization_mean_pct"] == 90
    assert row["device_memory_used_peak_mib"] == 4000
    with path.open("a") as handle:
        handle.write("t4, 50, N/A, N/A, N/A\n")
    assert bench.summarize_monitor(path)["gpu_utilization_mean_pct"] == 80
