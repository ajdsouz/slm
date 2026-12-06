"""Run controlled attention-head experiments on synthetic data."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from slm.config import ModelConfig
from slm.data import PackedTokenDataset
from slm.model import CausalSLM
from slm.training import TrainingConfig, train


def create_base_model_config() -> ModelConfig:
    """Return the original CPU smoke-test architecture."""
    return ModelConfig(
        block_size=16,
        d_model=32,
        d_ffn=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        max_positional_embed=16,
        rmsnorm_eps=1e-6,
        rope_theta=10000.0,
        dropout=0.1,
        vocab_size=16,
        activation="silu",
        pad_token_id=0,
        tie_word_embeddings=True,
    )


def create_training_config(seed: int = 42) -> TrainingConfig:
    """Return identical training settings for all architectures."""
    return TrainingConfig(
        max_steps=60,
        batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=0.01,
        warmup_steps=5,
        eval_every=20,
        eval_batches=4,
        checkpoint_every=20,
        seed=seed,
        device="cpu",
        precision="fp32",
    )

def create_datasets(
    config: ModelConfig,
) -> tuple[PackedTokenDataset, PackedTokenDataset]:
    """Create fresh training and validation datasets."""

    train_rows = [
        {"input_ids": [1, 2, 3, 4] * 8}
        for _ in range(32)
    ]

    val_rows = [
        {"input_ids": [1, 2, 3, 4] * 5}
        for _ in range(8)
    ]

    packing = {
        "block_size": config.block_size,
        "vocab_size": config.vocab_size,
        "pad_token_id": config.pad_token_id,
        "eos_token_id": 5,
    }

    return (
        PackedTokenDataset(train_rows, **packing),
        PackedTokenDataset(val_rows, **packing),
    )

def check_model(config: ModelConfig) -> None:
    """Verify forward shapes and finite backward gradients."""

    model = CausalSLM(config)
    model.train()

    input_ids = torch.tensor([
        [1, 2, 3, 4],
        [4, 3, 2, 1],
    ])

    labels = torch.tensor([
        [2, 3, 4, 1],
        [3, 2, 1, 4],
    ])

    logits, hidden_states = model(input_ids)

    assert logits.shape == (
        2, 4, config.vocab_size
    )

    assert hidden_states.shape == (
        2, 4, config.d_model
    )

    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        labels.reshape(-1),
    )

    assert torch.isfinite(loss)

    loss.backward()

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name

    print(f"Correctness check passed: {config.n_heads} heads")

def run_experiment(
    base_config: ModelConfig,
    training_config: TrainingConfig,
    n_heads: int,
    output_root: Path,
) -> dict[str, int | float | str]:
    """Train one model with the selected attention-head count."""

    model_config = replace(
        base_config,
        n_heads=n_heads,
        n_kv_heads=n_heads,
    )

    print("=" * 60)
    print(f"Running experiment: {n_heads} heads")
    print(f"Head dimension: {model_config.d_model // n_heads}")

    check_model(model_config)

    train_data, val_data = create_datasets(model_config)

    output_dir = output_root / f"heads-{n_heads}"

    summary = train(
        model_config,
        training_config,
        train_data,
        val_data,
        output_dir,
        metadata={
            "experiment": "attention_head_count",
            "dataset": "synthetic repeated tokens",
            "tokenizer": "none",
        },
    )

    return {
        "n_heads": n_heads,
        "n_kv_heads": n_heads,
        "head_dim": model_config.d_model // n_heads,
        **summary,
    }

def main() -> None:
    """Run and summarize controlled attention-head experiments."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--heads",
        type=int,
        nargs="+",
        default=[4, 2, 1],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/attention-heads-smoke"),
    )

    args = parser.parse_args()

    if len(set(args.heads)) != len(args.heads):
        parser.error("Head counts must be unique")

    torch.set_num_threads(1)

    base_config = create_base_model_config()
    training_config = create_training_config(args.seed)

    # Validate all architectures before training
    for n_heads in args.heads:
        replace(
            base_config,
            n_heads=n_heads,
            n_kv_heads=n_heads,
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    results = []

    for n_heads in args.heads:
        result = run_experiment(
            base_config,
            training_config,
            n_heads,
            args.output_dir,
        )

        results.append(result)

    summary_path = args.output_dir / "comparison.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n" + "=" * 60)
    print("Attention Heads Experiment Summary")

    for result in results:
        print(
            f"Heads: {result['n_heads']} | "
            f"Head dim: {result['head_dim']} | "
            f"Parameters: {result['parameters']} | "
            f"Val loss: {result['validation_loss']:.6f} | "
            f"PPL: {result['perplexity']:.4f} | "
            f"Training throughput: "
            f"{result['session_tokens_per_second']:.2f} tokens/s"
        )

    print(f"\nResults saved to {summary_path}")


if __name__ == "__main__":
    main()
