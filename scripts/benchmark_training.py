"""Measure this SLM's training throughput across context lengths and microbatches.

Each case runs in a fresh process. Effective tokens per optimizer update stay
fixed through gradient accumulation. Results describe the tested grid, not a
universal optimal batch size. No resources are provisioned by this script.
"""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from slm.config import ModelConfig
from slm.model import CausalSLM


def accumulation_steps(tokens_per_step: int, microbatch: int, context: int) -> int:
    """Reject configurations that change the effective batch silently."""
    size = microbatch * context
    if min(tokens_per_step, microbatch, context) < 1 or tokens_per_step % size:
        raise ValueError("Effective token batch must be a positive multiple of microbatch * context")
    return tokens_per_step // size


def resolve_device(name: str) -> torch.device:
    """Use the first scheduler-visible CUDA device when no index is supplied."""
    device = torch.device(name)
    return torch.device("cuda", 0) if device.type == "cuda" and device.index is None else device


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize_monitor(path: Path) -> dict[str, object]:
    """Parse optional nvidia-smi samples. Missing metrics remain null."""
    samples = []
    if path.exists():
        for row in csv.reader(path.read_text().splitlines()):
            if len(row) == 5:
                values = []
                for value in row[1:]:
                    try:
                        number = float(value.strip())
                        values.append(number if math.isfinite(number) else None)
                    except ValueError:
                        values.append(None)
                if any(value is not None for value in values):
                    samples.append(values)
    utilization = [s[0] for s in samples if s[0] is not None]
    memory = [s[2] for s in samples if s[2] is not None]
    power = [s[3] for s in samples if s[3] is not None]
    return {
        "gpu_monitor_samples": len(utilization),
        "gpu_utilization_mean_pct": statistics.mean(utilization) if len(utilization) >= 3 else None,
        "gpu_utilization_max_pct": max(utilization) if len(utilization) >= 3 else None,
        "device_memory_used_peak_mib": max(memory) if memory else None,
        "power_mean_w": statistics.mean(power) if power else None,
    }


def run_case(job: dict[str, object]) -> dict[str, object]:
    """Warm up Adam state, then time complete forward/backward/update cycles."""
    torch.set_num_threads(int(job["threads"]))
    torch.manual_seed(42)
    device = resolve_device(str(job["device"]))
    precision = str(job["precision"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no GPU measurement was made")
        torch.cuda.set_device(device)
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bf16")
    elif device.type != "cpu" or precision != "fp32":
        raise ValueError("CPU checks require fp32; supported devices are cpu and cuda")
    config = ModelConfig(**job["model"])
    model = CausalSLM(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    microbatch = int(job["microbatch"])
    accumulation = accumulation_steps(int(job["tokens_per_step"]), microbatch, config.block_size)
    data_info = {}
    if job.get("data_dir"):
        from datasets import load_from_disk
        from slm.data import PackedTokenDataset, make_loader

        saved = load_from_disk(str(job["data_dir"]), keep_in_memory=False)
        rows = saved[str(job["split"])].select_columns(["input_ids"])
        dataset = PackedTokenDataset(rows, block_size=config.block_size, vocab_size=config.vocab_size,
                                     pad_token_id=config.pad_token_id, eos_token_id=int(job["eos_token_id"]))
        loader = make_loader(dataset, microbatch)
        iterator = iter(loader)
        data_info = dataset.signature()

        def get_batch() -> dict[str, torch.Tensor]:
            nonlocal iterator
            for _ in range(3):
                batch = next(iterator, None)
                if batch is not None and batch["input_ids"].shape[0] == microbatch and bool((batch["labels"] != -100).all()):
                    return {k: v.to(device) for k, v in batch.items()}
                dataset.reset()
                iterator = iter(loader)
            raise ValueError("Benchmark data must contain at least one full, unpadded microbatch")
    else:
        tokens = torch.randint(config.vocab_size, (microbatch, config.block_size + 1), device=device)
        batch = {"input_ids": tokens[:, :-1].contiguous(), "labels": tokens[:, 1:].contiguous(),
                 "attention_mask": torch.ones((microbatch, config.block_size), dtype=torch.bool, device=device)}

        def get_batch() -> dict[str, torch.Tensor]:
            return batch

    def update() -> float:
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(accumulation):
            current = get_batch()
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != "fp32"):
                logits, _ = model(current["input_ids"], current["attention_mask"])
                loss = F.cross_entropy(logits.float().reshape(-1, config.vocab_size),
                                       current["labels"].reshape(-1), reduction="sum") / int(job["tokens_per_step"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite loss")
            loss_value += float(loss.detach())
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        return loss_value

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(int(job["warmup"])):
        update()
    synchronize()
    monitor_path = Path(str(job["result_path"])).with_suffix(".gpu.csv")
    monitor = monitor_handle = None
    monitor_note = "CPU smoke check; no GPU measurements"
    properties = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)
        uuid = getattr(properties, "uuid", None)
        monitor_note = "GPU UUID unavailable; utilization not sampled"
        if uuid:
            monitor_handle = monitor_path.open("w")
            try:
                monitor = subprocess.Popen([
                    "nvidia-smi", f"--id={uuid}",
                    "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw",
                    "--format=csv,noheader,nounits", "--loop-ms=200",
                ], stdout=monitor_handle, stderr=subprocess.DEVNULL)
                monitor_note = "Device-wide samples during measured rounds; not MFU. Use an otherwise idle GPU."
            except OSError:
                monitor_note = "nvidia-smi unavailable; utilization not sampled"
    timings = []
    try:
        for _ in range(int(job["repeats"])):
            synchronize()
            start = time.perf_counter()
            for _ in range(int(job["steps"])):
                last_loss = update()
            synchronize()
            timings.append(time.perf_counter() - start)
    finally:
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        if monitor_handle is not None:
            monitor_handle.close()
    median = statistics.median(timings)
    count = sum(p.numel() for p in model.parameters())
    source_hash = hashlib.sha256()
    for name in ("model.py", "layers.py", "functional.py", "config.py", "data.py"):
        source_hash.update((ROOT / "src/slm" / name).read_bytes())
    result = {
        "status": "ok", "model_config": asdict(config), "parameters_total": count,
        "parameters_excluding_embeddings": count - model.model.embed_tokens.weight.numel(),
        "model_source_sha256": source_hash.hexdigest(), "device": str(device),
        "device_name": properties.name if properties else "CPU (smoke check only)",
        "device_uuid": str(getattr(properties, "uuid", "")) if properties else None,
        "device_total_memory_bytes": properties.total_memory if properties else None,
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "precision": precision, "microbatch": microbatch, "context": config.block_size,
        "gradient_accumulation_steps": accumulation, "tokens_per_step": job["tokens_per_step"],
        "steps_per_round": job["steps"], "round_seconds": timings,
        "median_step_seconds": median / int(job["steps"]),
        "median_tokens_per_second": int(job["steps"]) * int(job["tokens_per_step"]) / median,
        "relative_timing_range": (max(timings) - min(timings)) / median,
        "last_loss_for_finiteness_only": last_loss,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if properties else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if properties else None,
        "mode": "saved-token-data" if job.get("data_dir") else "resident-synthetic",
        "data_signature": data_info, "gpu_monitor_note": monitor_note,
        "optimizer": {"name": "AdamW", "lr": 3e-4, "weight_decay": 0.1, "betas": [0.9, 0.999]},
        "compile": False, "attention_backend": "project manual attention", "seed": 42,
        **summarize_monitor(monitor_path),
    }
    return result


def worker(path: Path) -> None:
    job = json.loads(path.read_text())
    try:
        result = run_case(job)
    except torch.cuda.OutOfMemoryError as exc:
        result = {"status": "oom", "error": str(exc)}
    except Exception as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    write_json(Path(job["result_path"]), result)


def isolated_case(job_path: Path, timeout: int) -> dict[str, object]:
    with job_path.with_suffix(".log").open("w") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_path)],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {"status": "timeout", "timeout_seconds": timeout}
    job = json.loads(job_path.read_text())
    result_path = Path(job["result_path"])
    if code != 0 or not result_path.exists():
        return {"status": "error", "error": f"Worker exited {code}; see {job_path.with_suffix('.log').name}"}
    return json.loads(result_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--config", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--contexts", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--microbatches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--tokens-per-step", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--case-timeout", type=int, default=600)
    parser.add_argument("--data-dir", type=Path, help="Optional saved tokenized DatasetDict; otherwise resident synthetic inputs")
    parser.add_argument("--split", default="train")
    parser.add_argument("--eos-token-id", type=int)
    parser.add_argument("--list-only", action="store_true", help="Write the planned grid without running it")
    args = parser.parse_args()
    if args.worker_job:
        worker(args.worker_job)
        return
    if not args.config or not args.output_dir:
        parser.error("--config and --output-dir are required")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Run on one GPU per process, not through torchrun")
    if min(args.contexts + args.microbatches + [args.tokens_per_step, args.warmup, args.steps,
                                                args.repeats, args.threads, args.case_timeout]) < 1:
        parser.error("All lengths, counts, and timeouts must be positive")
    if args.data_dir and args.eos_token_id is None:
        parser.error("--data-dir also requires --eos-token-id from the tokenization configuration")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for index, path in enumerate(args.config):
        settings = json.loads(path.read_text())
        for context in sorted(set(args.contexts)):
            for microbatch in sorted(set(args.microbatches)):
                model = dict(settings["model"])
                model.update(block_size=context, max_positional_embed=context)
                ModelConfig(**model)
                name = f"{index}-{path.stem}-s{context}-b{microbatch}"
                job = {"name": name, "config_path": str(path.resolve()), "model": model,
                       "context": context, "microbatch": microbatch, "tokens_per_step": args.tokens_per_step,
                       "device": args.device, "precision": args.precision, "warmup": args.warmup,
                       "steps": args.steps, "repeats": args.repeats, "threads": args.threads,
                       "data_dir": str(args.data_dir.resolve()) if args.data_dir else None,
                       "split": args.split, "eos_token_id": args.eos_token_id,
                       "result_path": str(output / f"{name}.result.json")}
                try:
                    job["gradient_accumulation_steps"] = accumulation_steps(args.tokens_per_step, microbatch, context)
                except ValueError:
                    job["skip_reason"] = "Does not divide the fixed token batch"
                jobs.append(job)
    write_json(output / "plan.json", jobs)
    if args.list_only:
        print(f"Wrote {len(jobs)} planned cases; no measurements made")
        return
    rows = []
    for job in jobs:
        job_path = output / f"{job['name']}.job.json"
        write_json(job_path, job)
        result = {"status": "skipped", "reason": job["skip_reason"]} if "skip_reason" in job else isolated_case(job_path, args.case_timeout)
        row = {"name": job["name"], "config_path": job["config_path"], "context": job["context"],
               "microbatch": job["microbatch"], **result}
        rows.append(row)
        write_json(output / "results.json", rows)
        print(json.dumps({k: row[k] for k in ("name", "status", "median_tokens_per_second") if k in row}), flush=True)
    fields = ["name", "status", "device_name", "mode", "context", "microbatch", "gradient_accumulation_steps",
              "tokens_per_step", "precision", "parameters_total", "parameters_excluding_embeddings",
              "median_tokens_per_second", "median_step_seconds", "relative_timing_range", "peak_allocated_bytes",
              "peak_reserved_bytes", "device_total_memory_bytes", "gpu_utilization_mean_pct", "gpu_monitor_samples"]
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    best = {}
    for row in rows:
        if row["status"] == "ok":
            key = f"{row['config_path']}|context={row['context']}"
            if key not in best or row["median_tokens_per_second"] > best[key]["median_tokens_per_second"]:
                best[key] = row
    write_json(output / "best_observed.json", {"scope": "Best measured case in this grid; CPU results are smoke checks only", "cases": list(best.values())})
    if any(row["status"] in ("error", "timeout") for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
