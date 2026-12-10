"""Exercise the actual trainer, including restart and token-weighted updates."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from slm.config import ModelConfig
from slm.data import PackedTokenDataset
from slm.training import TrainingConfig, learning_rate_at, train


@pytest.fixture
def model_config() -> ModelConfig:
    return ModelConfig(
        block_size=4, d_model=16, d_ffn=32, n_layers=1,
        n_heads=2, n_kv_heads=2, max_positional_embed=4,
        rmsnorm_eps=1e-6, rope_theta=10000.0, dropout=0.2,
        vocab_size=16, activation="silu", pad_token_id=0,
        tie_word_embeddings=True,
    )


def data(rows: list[list[int]] | None = None) -> PackedTokenDataset:
    if rows is None:
        rows = [[1, 2, 3, 4, 5], [6, 7], [8, 3, 2, 1], [4, 5, 6]]
    return PackedTokenDataset([{"input_ids": row} for row in rows], block_size=4,
                              vocab_size=16, pad_token_id=0, eos_token_id=9)


def test_resume_matches_uninterrupted_training(model_config: ModelConfig, tmp_path: Path) -> None:
    """Restore Adam, dropout RNG and a mid-document cursor across epochs."""
    config = TrainingConfig(max_steps=12, batch_size=2, gradient_accumulation_steps=2,
                            warmup_steps=2, learning_rate=0.01, eval_every=4,
                            checkpoint_every=4, eval_batches=2)
    train(model_config, config, data(), data([[1, 2, 3]]), tmp_path / "full")
    train(model_config, config, data(), data([[1, 2, 3]]), tmp_path / "resume", stop_after=7)
    train(model_config, config, data(), data([[1, 2, 3]]), tmp_path / "resume",
          resume=tmp_path / "resume/latest.pt")
    full = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resume/latest.pt", weights_only=True)
    for key in full["model"]:
        torch.testing.assert_close(full["model"][key], resumed["model"][key], rtol=0, atol=0)
    for key in ("step", "epoch", "total_tokens", "data_cursor"):
        assert full[key] == resumed[key]
    assert full["epoch"] > 0
    torch.testing.assert_close(full["torch_rng"], resumed["torch_rng"], rtol=0, atol=0)
    full_losses = [row["train_loss"] for row in map(json.loads, (tmp_path / "full/metrics.jsonl").read_text().splitlines()) if row["event"] == "train"]
    resumed_losses = [row["train_loss"] for row in map(json.loads, (tmp_path / "resume/metrics.jsonl").read_text().splitlines()) if row["event"] == "train"]
    assert resumed_losses == full_losses


def test_accumulation_weights_partial_batches_by_tokens(model_config: ModelConfig, tmp_path: Path) -> None:
    """Unequal microbatch sizes produce the same update as one combined batch."""
    config = TrainingConfig(max_steps=1, batch_size=3, warmup_steps=0, eval_batches=1)
    rows = [[1, 2, 3, 4, 5, 6, 7, 8, 10]]
    model_config = replace(model_config, dropout=0.0)
    train(model_config, config, data(rows), data([[1, 2]]), tmp_path / "large")
    train(model_config, replace(config, batch_size=2, gradient_accumulation_steps=2),
          data(rows), data([[1, 2]]), tmp_path / "accumulated")
    large = torch.load(tmp_path / "large/latest.pt", weights_only=True)
    small = torch.load(tmp_path / "accumulated/latest.pt", weights_only=True)
    assert large["total_tokens"] == small["total_tokens"] == 9
    for key in large["model"]:
        torch.testing.assert_close(large["model"][key], small["model"][key], rtol=1e-5, atol=1e-6)


def test_repeated_tokens_learn(model_config: ModelConfig, tmp_path: Path) -> None:
    config = TrainingConfig(max_steps=40, batch_size=4, warmup_steps=2,
                            learning_rate=0.02, eval_every=20, eval_batches=2)
    rows = [[1, 2, 3] * 4 + [9]] * 8
    summary = train(model_config, config, data(rows), data([[1, 2, 3, 9]] * 4), tmp_path)
    first = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[0])
    assert float(summary["validation_loss"]) < first["validation_loss"] / 2
    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "summary.json").is_file()


def test_wrong_resume_config_rejected(model_config: ModelConfig, tmp_path: Path) -> None:
    config = TrainingConfig(max_steps=3, warmup_steps=0)
    train(model_config, config, data(), data(), tmp_path, stop_after=1)
    with pytest.raises(ValueError, match="does not match"):
        train(model_config, replace(config, learning_rate=0.5), data(), data(), tmp_path,
              resume=tmp_path / "latest.pt")
    with pytest.raises(ValueError, match="empty output"):
        train(model_config, config, data(), data(), tmp_path)


def test_empty_training_rejected(model_config: ModelConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no next-token"):
        train(model_config, TrainingConfig(max_steps=1, warmup_steps=0), data([]), data(), tmp_path)


def test_schedule_boundaries() -> None:
    config = TrainingConfig(max_steps=6, warmup_steps=2, learning_rate=0.01, min_lr_ratio=0.1)
    assert learning_rate_at(0, config) == pytest.approx(0.005)
    assert learning_rate_at(1, config) == pytest.approx(0.01)
    assert learning_rate_at(2, config) == pytest.approx(0.01)
    assert learning_rate_at(5, config) == pytest.approx(0.001)

def test_wsd_schedule_boundaries() -> None:
    config = TrainingConfig(
        max_steps=10,
        warmup_steps=2,
        learning_rate=1e-3,
        min_lr_ratio=0.01,
        lr_schedule="wsd",
        decay_start_step=7,
    )

    # Warmup
    assert learning_rate_at(0, config) == pytest.approx(5e-4)
    assert learning_rate_at(1, config) == pytest.approx(1e-3)

    # Stable phase
    for step in range(2, 7):
        assert learning_rate_at(step, config) == pytest.approx(1e-3)

    # Decay phase
    assert learning_rate_at(7, config) < 1e-3
    assert learning_rate_at(8, config) < learning_rate_at(7, config)
    assert learning_rate_at(9, config) == pytest.approx(1e-5)

def test_wsd_stable_only() -> None:
    config = TrainingConfig(
        max_steps=10,
        warmup_steps=2,
        learning_rate=1e-3,
        lr_schedule="wsd",
        decay_start_step=None,
    )

    assert learning_rate_at(0, config) == pytest.approx(5e-4)

    for step in range(1, 10):
        assert learning_rate_at(step, config) == pytest.approx(1e-3)

def test_invalid_wsd_config() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(lr_schedule="unknown")

    with pytest.raises(ValueError):
        TrainingConfig(
            lr_schedule="wsd",
            max_steps=10,
            warmup_steps=3,
            decay_start_step=2,
        )

    with pytest.raises(ValueError):
        TrainingConfig(
            lr_schedule="cosine",
            decay_start_step=20,
        )


def test_wsd_decay_branch(
    model_config: ModelConfig,
    tmp_path: Path,
) -> None:
    stable_config = TrainingConfig(
        max_steps=12,
        warmup_steps=2,
        learning_rate=1e-3,
        min_lr_ratio=0.01,
        lr_schedule="wsd",
        eval_batches=2,
    )

    # Train a shared stable trajectory.
    train(
        model_config,
        stable_config,
        data(),
        data([[1, 2, 3]]),
        tmp_path / "stable",
        stop_after=7,
    )

    checkpoint = tmp_path / "stable/latest.pt"

    # Create a separate decay branch.
    decay_config = replace(
        stable_config,
        max_steps=10,
        decay_start_step=7,
    )

    train(
        model_config,
        decay_config,
        data(),
        data([[1, 2, 3]]),
        tmp_path / "decay",
        resume=checkpoint,
        branch_decay=True,
    )

    # Compare against an uninterrupted WSD run.
    train(
        model_config,
        decay_config,
        data(),
        data([[1, 2, 3]]),
        tmp_path / "full",
    )

    branched = torch.load(
        tmp_path / "decay/latest.pt",
        weights_only=True,
    )

    full = torch.load(
        tmp_path / "full/latest.pt",
        weights_only=True,
    )

    for key in full["model"]:
        torch.testing.assert_close(
            branched["model"][key],
            full["model"][key],
            rtol=0,
            atol=0,
        )

    assert branched["step"] == 10
    assert branched["total_tokens"] == full["total_tokens"]
    assert branched["data_cursor"] == full["data_cursor"]

    # The original checkpoint must remain unchanged.
    stable = torch.load(checkpoint, weights_only=True)
    assert stable["step"] == 7

    # Ordinary resume must still reject a changed schedule.
    with pytest.raises(ValueError):
        train(
            model_config,
            decay_config,
            data(),
            data([[1, 2, 3]]),
            tmp_path / "invalid",
            resume=checkpoint,
        )

    # Branching must not allow unrelated hyperparameter changes.
    with pytest.raises(ValueError):
        train(
            model_config,
            replace(decay_config, learning_rate=5e-3),
            data(),
            data([[1, 2, 3]]),
            tmp_path / "invalid-lr",
            resume=checkpoint,
            branch_decay=True,
        )



def test_cli_with_saved_tokens_and_local_tokenizer(tmp_path: Path, model_config: ModelConfig) -> None:
    """Use the real CLI/data path without downloading a corpus or tokenizer."""
    from dataclasses import asdict

    datasets = pytest.importorskip("datasets")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocabulary = {"[PAD]": 0, "[EOS]": 9, "[UNK]": 15}
    vocabulary.update({f"t{i}": i for i in range(16) if i not in (0, 9, 15)})
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    saved = datasets.DatasetDict({
        "train": datasets.Dataset.from_dict({"input_ids": [[1, 2, 3, 4]] * 4}),
        "test": datasets.Dataset.from_dict({"input_ids": [[1, 2, 3]] * 2}),
    })
    saved.save_to_disk(str(tmp_path / "data"))
    settings = {
        "tokenizer": str(tmp_path / "tokenizer"), "model": asdict(model_config),
        "training": asdict(TrainingConfig(max_steps=2, warmup_steps=0)),
    }
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(settings))
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, "-m", "slm.train", "--config", str(config_path),
               "--data-dir", str(tmp_path / "data"), "--output-dir", str(tmp_path / "run")]
    subprocess.run(command + ["--stop-after", "1"], env=env, check=True, capture_output=True, text=True)
    subprocess.run(command + ["--resume", str(tmp_path / "run/latest.pt")],
                   env=env, check=True, capture_output=True, text=True)
    summary = json.loads((tmp_path / "run/summary.json").read_text())
    assert summary["step"] == 2
    assert summary["validation_tokens"] > 0
