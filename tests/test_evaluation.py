"""Regression tests for token-level evaluation metrics."""

import math

import pytest
import torch
from torch import Tensor, nn

from slm.evaluation import evaluate


class FixedLogitModel(nn.Module):
    """Return the same vocabulary logits at each token position."""

    def __init__(self, scores: list[float]) -> None:
        super().__init__()
        self.scores = nn.Parameter(torch.tensor(scores))

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        assert not self.training
        assert not torch.is_grad_enabled()
        logits = self.scores.expand(*input_ids.shape, -1)
        return logits, logits


def test_uniform_predictions() -> None:
    """Uniform probability 1/4 gives loss ln(4) and perplexity 4."""
    model = FixedLogitModel([0.0, 0.0, 0.0, 0.0]).eval()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[2, 3, 1]]),
    }
    result = evaluate(model, [batch], device="cpu")
    assert result.validation_loss == pytest.approx(math.log(4))
    assert result.perplexity == pytest.approx(4.0)
    assert result.num_tokens == 3
    assert not model.training


def test_token_weighted_average() -> None:
    """One target has probability 3/4; three have probability 1/4."""
    model = FixedLogitModel([0.0, math.log(3)])
    batches = [
        {"input_ids": torch.tensor([[0]]), "labels": torch.tensor([[1]])},
        {"input_ids": torch.tensor([[1, 0, 0]]), "labels": torch.tensor([[0, 0, 0]])},
    ]
    result = evaluate(model, batches, device="cpu")
    expected = (-math.log(0.75) - 3 * math.log(0.25)) / 4
    assert result.validation_loss == pytest.approx(expected)
    assert result.perplexity == pytest.approx(math.exp(expected))
    assert result.num_tokens == 4
    assert model.training
    assert model.scores.grad is None


def test_padding_and_ignored_labels() -> None:
    """Only the first target counts; ignored and masked positions do not."""
    model = FixedLogitModel([0.0, math.log(3)])
    batch = {
        "input_ids": torch.tensor([[0, 1, 0]]),
        "labels": torch.tensor([[1, -100, 0]]),
        "attention_mask": torch.tensor([[1, 1, 0]]),
    }
    result = evaluate(model, [batch], device="cpu")
    assert result.num_tokens == 1
    assert result.validation_loss == pytest.approx(-math.log(0.75))
    assert result.perplexity == pytest.approx(4 / 3)


@pytest.mark.parametrize("empty", [True, False])
def test_no_valid_tokens(empty: bool) -> None:
    """Reject empty and all-ignored data, restoring training mode on error."""
    model = FixedLogitModel([0.0, 0.0])
    batches = [] if empty else [{
        "input_ids": torch.tensor([[0]]),
        "labels": torch.tensor([[-100]]),
    }]
    with pytest.raises(ValueError, match="No valid evaluation tokens"):
        evaluate(model, batches, device="cpu")
    assert model.training


def test_evaluate_real_model() -> None:
    """Check real CausalSLM logits, padding and restoration of training mode."""
    from slm.config import ModelConfig
    from slm.model import CausalSLM

    torch.manual_seed(7)
    config = ModelConfig(
        block_size=8, d_model=32, d_ffn=64, n_layers=2,
        n_heads=4, n_kv_heads=2, max_positional_embed=8,
        rmsnorm_eps=1e-6, rope_theta=10000.0, dropout=0.1,
        vocab_size=32, activation="silu", pad_token_id=0,
        tie_word_embeddings=True,
    )
    model = CausalSLM(config).eval()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "labels": torch.tensor([[2, 3, -100, -100]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
    }
    with torch.no_grad():
        logits, _ = model(batch["input_ids"], batch["attention_mask"])
        log_probs = torch.log_softmax(logits[0, :2], dim=-1)
        expected = float(-(log_probs[0, 2] + log_probs[1, 3]).item() / 2)

    model.train()
    result = evaluate(model, [batch], device="cpu")
    assert result.validation_loss == pytest.approx(expected)
    assert result.perplexity == pytest.approx(math.exp(expected))
    assert result.num_tokens == 2
    assert model.training
    assert all(p.grad is None for p in model.parameters())
