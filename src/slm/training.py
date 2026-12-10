"""Single-device pretraining with validation and resumable checkpoints."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .data import PackedTokenDataset, make_loader
from .evaluation import evaluate
from .model import CausalSLM


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer-step budget and settings for one CPU or CUDA device."""

    max_steps: int = 100
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_every: int = 25
    eval_batches: int = 20
    checkpoint_every: int = 25
    seed: int = 42
    device: str = "cpu"
    precision: str = "fp32"
    lr_schedule: str = "cosine"
    decay_start_step: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_steps", "batch_size", "gradient_accumulation_steps",
                     "eval_every", "eval_batches", "checkpoint_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps)")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.lr_schedule not in ("cosine", "wsd"):
            raise ValueError("lr_schedule must be cosine or wsd")
        if self.decay_start_step is not None:
            if self.lr_schedule != "wsd":
                raise ValueError(
                    "decay_start_step is only supported for WSD"
                )

            if not self.warmup_steps <= self.decay_start_step < self.max_steps:
                raise ValueError(
                    "decay_start_step must be in [warmup_steps, max_steps)"
                )
        if not all(math.isfinite(x) and x > 0 for x in (self.learning_rate, self.max_grad_norm)):
            raise ValueError("learning_rate and max_grad_norm must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("precision must be fp32, bf16 or fp16")
        if torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("Training currently supports CPU and CUDA")
        if torch.device(self.device).type == "cpu" and self.precision != "fp32":
            raise ValueError("CPU training uses fp32")



def learning_rate_at(step: int, config: TrainingConfig) -> float:
    """Return the learning rate for a zero-based optimizer step."""
    # Phase 1: Linear warmup (shared by both schedules)
    if step < config.warmup_steps:
        return (config.learning_rate * (step + 1) / config.warmup_steps)
    # Warmup-Stable-Decay schedule
    if config.lr_schedule == "wsd":

        # Phase 2: Stable learning rate
        if (
            config.decay_start_step is None
            or step < config.decay_start_step
        ):
            return config.learning_rate

        # Phase 3: Cosine decay
        decay_steps = config.max_steps - config.decay_start_step

        progress = (
            step - config.decay_start_step + 1
        ) / decay_steps

        progress = min(1.0, max(0.0, progress))

        scale = (
            config.min_lr_ratio
            + (1 - config.min_lr_ratio)
            * (1 + math.cos(math.pi * progress))
            / 2
        )

        return config.learning_rate * scale

    # Original cosine schedule (unchanged)
    span = max(1, config.max_steps - config.warmup_steps - 1)

    progress = min(
        1.0,
        max(0.0, (step - config.warmup_steps) / span),
    )

    scale = (
        config.min_lr_ratio
        + (1 - config.min_lr_ratio)
        * (1 + math.cos(math.pi * progress))
        / 2
    )

    return config.learning_rate * scale



def _write_json(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def train(
    model_config: ModelConfig,
    config: TrainingConfig,
    train_data: PackedTokenDataset,
    validation_data: PackedTokenDataset,
    output_dir: Path,
    *,
    resume: Path | None = None,
    branch_decay: bool = False,
    stop_after: int | None = None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, float | int | str]:
    """Train, evaluate and save latest.pt plus JSON metrics in output_dir.

    max_steps counts optimizer updates, not microbatches. A checkpoint stores
    model, optimizer, scaler, random states, schedule settings and the consumed
    data cursor. stop_after pauses a run without changing its planned schedule.
    Resume requires the same model, data and training settings. Validation uses
    a fixed prefix of at most eval_batches batches, always in float32.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This trainer supports one process; do not launch with torchrun")
    if train_data is validation_data:
        raise ValueError("Training and validation require separate dataset objects")
    for data in (train_data, validation_data):
        if (data.block_size != model_config.block_size or data.vocab_size != model_config.vocab_size
                or data.pad_token_id != model_config.pad_token_id):
            raise ValueError("Dataset packing settings do not match model configuration")
    target_step = config.max_steps if stop_after is None else stop_after
    if not 1 <= target_step <= config.max_steps:
        raise ValueError("stop_after must be in [1, max_steps]")
    device = torch.device(config.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("The selected GPU does not support bf16")

    output_dir.mkdir(parents=True, exist_ok=True)
    if resume is None and any(output_dir.iterdir()):
        raise ValueError("Use an empty output directory or resume an existing checkpoint")
    if branch_decay:
        if resume is None:
            raise ValueError("branch_decay requires a resume checkpoint")
        if any(output_dir.iterdir()):
            raise ValueError("Use a new empty output directory for a decay branch")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = CausalSLM(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
    step = epoch = total_tokens = 0
    best_loss = math.inf
    train_data.reset()
    validation_data.reset()
    data_signature = {"train": train_data.signature(), "validation": validation_data.signature()}
    provenance = {} if metadata is None else dict(metadata)



    if resume is not None:
        state = torch.load(
            resume,
            map_location="cpu",
            weights_only=True,
        )

        saved_config = TrainingConfig(**state["training_config"])

        if (
            state["model_config"] != asdict(model_config)
            or state["data_signature"] != data_signature
            or state["metadata"] != provenance
        ):
            raise ValueError(
                "Checkpoint configuration or dataset does not match this run"
            )

        if branch_decay:
            # Only branch from a WSD run that has not decayed.
            if (
                saved_config.lr_schedule != "wsd"
                or saved_config.decay_start_step is not None
                or config.lr_schedule != "wsd"
            ):
                raise ValueError(
                    "Decay branching requires a stable WSD checkpoint"
                )

            if (
                state["step"] < saved_config.warmup_steps
                or config.decay_start_step != state["step"]
            ):
                raise ValueError(
                    "Decay must start at the saved stable step"
                )

            # Only these two settings may change.
            old_settings = asdict(saved_config)
            new_settings = asdict(config)

            for key in ("max_steps", "decay_start_step"):
                old_settings.pop(key)
                new_settings.pop(key)

            if old_settings != new_settings:
                raise ValueError(
                    "Other training settings must not change when branching"
                )

        elif saved_config != config:
            raise ValueError(
                "Checkpoint configuration or dataset does not match this run"
            )

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, total_tokens = state["step"], state["epoch"], state["total_tokens"]
        best_loss = state["best_validation_loss"]
        train_data.load_state_dict(state["data_cursor"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if target_step <= step:
            raise ValueError("The requested stop step must be after the saved checkpoint")



    parameters = sum(p.numel() for p in model.parameters())
    embedding_parameters = model.model.embed_tokens.weight.numel()
    run_info = {
        "model": asdict(model_config), "training": asdict(config),
        "data": data_signature, "metadata": provenance,
        "parameters": parameters, "parameters_excluding_embeddings": parameters - embedding_parameters,
    }
    _write_json(output_dir / "config.json", run_info)
    train_loader = make_loader(train_data, config.batch_size)
    val_loader = make_loader(validation_data, config.batch_size)
    iterator = iter(train_loader)
    log_path = output_dir / "metrics.jsonl"

    def log(record: Mapping[str, object]) -> None:
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def validate() -> dict[str, float | int]:
        result = evaluate(model, islice(val_loader, config.eval_batches), device=device)
        return {"validation_loss": result.validation_loss, "perplexity": result.perplexity,
                "validation_tokens": result.num_tokens}

    def save_checkpoint() -> None:
        state = {
            "version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "model_config": asdict(model_config),
            "training_config": asdict(config), "data_signature": data_signature,
            "metadata": provenance, "step": step, "epoch": epoch, "total_tokens": total_tokens,
            "best_validation_loss": best_loss, "data_cursor": train_data.state_dict(),
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        temporary = output_dir / "latest.pt.tmp"
        torch.save(state, temporary)
        temporary.replace(output_dir / "latest.pt")

    metrics = validate()
    best_loss = min(best_loss, float(metrics["validation_loss"]))
    log({"event": "resume" if resume else "initial", "step": step, **metrics})
    start_time = time.perf_counter()
    start_tokens = total_tokens
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while step < target_step:
        batches = []
        for _ in range(config.gradient_accumulation_steps):
            batch = next(iterator, None)
            if batch is None:
                epoch += 1
                train_data.reset()
                iterator = iter(train_loader)
                batch = next(iterator, None)
                if batch is None:
                    raise ValueError("Training data contains no next-token examples")
            batches.append(batch)
        num_tokens = sum(int((batch["labels"] != -100).sum()) for batch in batches)
        lr = learning_rate_at(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train()
        total_loss = 0.0
        for batch in batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=config.precision != "fp32"):
                logits, _ = model(batch["input_ids"], attention_mask=batch["attention_mask"])
                loss_sum = F.cross_entropy(logits.float().reshape(-1, model_config.vocab_size),
                                           batch["labels"].reshape(-1), ignore_index=-100, reduction="sum")
                loss = loss_sum / num_tokens
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss before optimizer step {step + 1}")
            total_loss += float(loss_sum.detach())
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        total_tokens += num_tokens
        record = {"event": "train", "step": step, "epoch": epoch, "train_loss": total_loss / num_tokens,
                  "learning_rate": lr, "grad_norm": float(grad_norm), "total_tokens": total_tokens}
        if step % config.eval_every == 0 or step == target_step:
            metrics = validate()
            best_loss = min(best_loss, float(metrics["validation_loss"]))
            record.update(metrics)
        log(record)
        if step % config.checkpoint_every == 0 or step == target_step:
            save_checkpoint()

    elapsed = time.perf_counter() - start_time
    summary: dict[str, float | int | str] = {
        "step": step, "epoch": epoch, "total_tokens": total_tokens,
        "best_validation_loss": best_loss, **metrics,
        "session_seconds": elapsed, "session_tokens_per_second": (total_tokens - start_tokens) / elapsed,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "parameters": parameters, "parameters_excluding_embeddings": parameters - embedding_parameters,
        "checkpoint": str(output_dir / "latest.pt"),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary
