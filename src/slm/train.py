"""Command-line entry point: python -m slm.train."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .config import ModelConfig
from .data import PackedTokenDataset
from .training import TrainingConfig, train


def main() -> None:
    """Run a synthetic smoke test or train from a saved DatasetDict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON model and training settings")
    parser.add_argument("--data-dir", type=Path, help="DatasetDict saved by make_splits.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Resume latest.pt with the original settings")
    parser.add_argument("--branch-decay", action="store_true", help="Start a decay branch from a stable WSD checkpoint")
    parser.add_argument("--stop-after", type=int, help="Pause at this optimizer step without changing the schedule")
    parser.add_argument("--smoke-test", action="store_true", help="Use small synthetic token data on CPU")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)

    if args.smoke_test:
        if args.config is not None or args.data_dir is not None:
            parser.error("--smoke-test supplies its own config and data")
        model_config = ModelConfig(
            block_size=16, d_model=32, d_ffn=64, n_layers=2,
            n_heads=4, n_kv_heads=4, max_positional_embed=16,
            rmsnorm_eps=1e-6, rope_theta=10000.0, dropout=0.1,
            vocab_size=16, activation="silu", pad_token_id=0,
            tie_word_embeddings=True,
        )
        training_config = TrainingConfig(
            max_steps=60, batch_size=4, gradient_accumulation_steps=2,
            learning_rate=0.01, warmup_steps=5, eval_every=20,
            eval_batches=4, checkpoint_every=20,
        )
        train_rows = [{"input_ids": [1, 2, 3, 4] * 8} for _ in range(32)]
        val_rows = [{"input_ids": [1, 2, 3, 4] * 5} for _ in range(8)]
        eos_token_id = 5
        metadata = {"dataset": "synthetic repeated tokens", "tokenizer": "none"}
    else:
        if args.config is None or args.data_dir is None:
            parser.error("Provide --config and --data-dir, or use --smoke-test")
        from datasets import DatasetDict, load_from_disk
        from transformers import AutoTokenizer

        settings = json.loads(args.config.read_text())
        tokenizer_name = settings["tokenizer"]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer is None or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
            raise ValueError("The tokenizer must define EOS and padding token IDs")
        model_settings = dict(settings["model"])
        for key, value in (("vocab_size", len(tokenizer)), ("pad_token_id", tokenizer.pad_token_id)):
            if key in model_settings and model_settings[key] != value:
                raise ValueError(f"Model {key} does not match the preprocessing tokenizer")
            model_settings[key] = value
        model_config = ModelConfig(**model_settings)
        training_config = TrainingConfig(**settings["training"])
        saved = load_from_disk(str(args.data_dir), keep_in_memory=False)
        train_split = settings.get("train_split", "train")
        validation_split = settings.get("validation_split", "test")
        if not isinstance(saved, DatasetDict) or train_split not in saved or validation_split not in saved:
            raise ValueError("Expected a DatasetDict containing the configured train and validation splits")
        if train_split == validation_split:
            raise ValueError("Training and validation splits must be different")
        train_rows = saved[train_split].select_columns(["input_ids"])
        val_rows = saved[validation_split].select_columns(["input_ids"])
        eos_token_id = tokenizer.eos_token_id
        metadata = {
            "dataset": str(args.data_dir.resolve()), "tokenizer": tokenizer_name,
            "train_split": train_split, "validation_split": validation_split,
        }

    packing = {
        "block_size": model_config.block_size, "vocab_size": model_config.vocab_size,
        "pad_token_id": model_config.pad_token_id, "eos_token_id": eos_token_id,
    }
    print(json.dumps({"model": asdict(model_config), "training": asdict(training_config)}), flush=True)
    summary = train(
        model_config,
        training_config,
        PackedTokenDataset(train_rows, **packing),
        PackedTokenDataset(val_rows, **packing),
        args.output_dir,
        resume=args.resume,
        branch_decay=args.branch_decay,
        stop_after=args.stop_after,
        metadata=metadata,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
