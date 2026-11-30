"""Regression checks for the assembled model and a small CPU training run."""

from dataclasses import asdict, replace
from pathlib import Path
import json

import pytest
import torch
import torch.nn.functional as F

from slm.config import ModelConfig
from slm.functional import attention
from slm.model import CausalSLM


@pytest.fixture
def tiny_config() -> ModelConfig:
    torch.manual_seed(7)
    return ModelConfig(
        block_size=8, d_model=32, d_ffn=64, n_layers=2,
        n_heads=4, n_kv_heads=2, max_positional_embed=8,
        rmsnorm_eps=1e-6, rope_theta=10000.0, dropout=0.0,
        vocab_size=32, activation="silu", pad_token_id=0,
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize("length", [1, 3, 8])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_model_accepts_integer_short_and_full_sequences(
    tiny_config: ModelConfig, length: int, dtype: torch.dtype
) -> None:
    model = CausalSLM(tiny_config)
    ids = torch.randint(1, tiny_config.vocab_size, (2, length), dtype=dtype)
    logits, hidden = model(ids)
    assert logits.shape == (2, length, tiny_config.vocab_size)
    assert hidden.shape == (2, length, tiny_config.d_model)
    assert torch.isfinite(logits).all()


def test_model_is_causal(tiny_config: ModelConfig) -> None:
    model = CausalSLM(tiny_config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    changed = ids.clone()
    changed[:, -1] = 9
    original_logits, _ = model(ids)
    changed_logits, _ = model(changed)
    torch.testing.assert_close(original_logits[:, :-1], changed_logits[:, :-1])


def test_eval_disables_dropout(tiny_config: ModelConfig) -> None:
    model = CausalSLM(replace(tiny_config, dropout=0.5))
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    model.eval()
    first, _ = model(ids)
    second, _ = model(ids)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    model.train()
    first, _ = model(ids)
    second, _ = model(ids)
    assert not torch.equal(first, second)


def test_fully_masked_attention_has_zero_output_and_finite_gradients() -> None:
    torch.manual_seed(11)
    q = torch.randn(1, 2, 4, requires_grad=True)
    k = torch.randn(1, 2, 4, requires_grad=True)
    v = torch.randn(1, 2, 3, requires_grad=True)
    mask = torch.tensor([[[False, False], [True, True]]])
    result, weights = attention(q, k, v, mask=mask)
    reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(weights[:, 0], torch.zeros_like(weights[:, 0]))
    result.square().sum().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_padded_model_has_finite_outputs_and_gradients(tiny_config: ModelConfig) -> None:
    model = CausalSLM(tiny_config)
    ids = torch.tensor([[0, 0, 1, 2, 3], [0, 0, 0, 0, 0]])
    mask = ids != 0
    logits, hidden = model(ids, mask)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(hidden).all()
    # Only real tokens contribute to this loss; padding must not poison gradients.
    logits[mask].square().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_padding_does_not_change_real_token_predictions(tiny_config: ModelConfig) -> None:
    model = CausalSLM(tiny_config).eval()
    plain, _ = model(torch.tensor([[1, 2, 3]]))
    left, _ = model(torch.tensor([[0, 0, 1, 2, 3]]), torch.tensor([[0, 0, 1, 1, 1]]))
    right, _ = model(torch.tensor([[1, 2, 3, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]]))
    torch.testing.assert_close(plain, left[:, -3:])
    torch.testing.assert_close(plain, right[:, :3])


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_mqa_gqa_and_mha_backward(tiny_config: ModelConfig, kv_heads: int) -> None:
    model = CausalSLM(replace(tiny_config, n_kv_heads=kv_heads))
    ids = torch.tensor([[1, 2, 3, 4]])
    logits, _ = model(ids)
    F.cross_entropy(logits.flatten(0, 1), torch.tensor([2, 3, 4, 5])).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())


@pytest.mark.parametrize("tied", [False, True])
def test_embedding_weight_tying_is_configurable(tiny_config: ModelConfig, tied: bool) -> None:
    model = CausalSLM(replace(tiny_config, tie_word_embeddings=tied))
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tied
    torch.testing.assert_close(
        model.model.embed_tokens.weight[0], torch.zeros(tiny_config.d_model)
    )


def test_generation_grows_beyond_context_and_restores_mode(tiny_config: ModelConfig) -> None:
    model = CausalSLM(replace(tiny_config, dropout=0.5)).train()
    prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
    first = model.generate(prompt, max_new_tokens=12, top_k=1)
    second = model.generate(prompt, max_new_tokens=12, top_k=1)
    assert first.shape == (2, 15)
    torch.testing.assert_close(first[:, :3], prompt)
    torch.testing.assert_close(first, second)
    assert model.training
    assert torch.all((first >= 0) & (first < tiny_config.vocab_size))


def test_generation_keeps_finished_rows_at_eos(
    tiny_config: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = CausalSLM(tiny_config)
    calls = 0

    def predictable_forward(
        self: CausalSLM, input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        batch, sequence = input_ids.shape
        logits = torch.full((batch, sequence, self.config.vocab_size), -100.0)
        chosen = [2, 3] if calls == 0 else [5, 2]
        for row, token in enumerate(chosen):
            logits[row, -1, token] = 100.0
        calls += 1
        return logits, torch.zeros(batch, sequence, self.config.d_model)

    monkeypatch.setattr(CausalSLM, "forward", predictable_forward)
    generated = model.generate(torch.tensor([[1], [1]]), max_new_tokens=5, top_k=1, eos_token_id=2)
    torch.testing.assert_close(generated, torch.tensor([[1, 2, 2], [1, 3, 2]]))
    assert calls == 2


@pytest.mark.parametrize(
    "changes",
    [{"d_model": 30}, {"n_kv_heads": 3}, {"d_model": 12}, {"dropout": -0.1}],
)
def test_invalid_attention_config_is_rejected(tiny_config: ModelConfig, changes: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        replace(tiny_config, **changes)


def test_model_rejects_context_overflow(tiny_config: ModelConfig) -> None:
    with pytest.raises(ValueError, match="Sequence length"):
        CausalSLM(tiny_config)(torch.ones(1, 9, dtype=torch.long))


def test_toy_training_and_checkpoint_resume(tiny_config: ModelConfig, tmp_path: Path) -> None:
    """Overfit synthetic next-token data and reproduce one resumed optimizer step."""
    config = replace(tiny_config, dropout=0.1)
    model = CausalSLM(config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    tokens = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4, 1], [4, 3, 2, 1, 4, 3, 2, 1, 4]])
    inputs, labels = tokens[:, :-1], tokens[:, 1:]

    def loss_for(current: CausalSLM) -> torch.Tensor:
        logits, _ = current(inputs)
        return F.cross_entropy(logits.reshape(-1, config.vocab_size), labels.reshape(-1))

    def step(current: CausalSLM, current_optimizer: torch.optim.Optimizer) -> float:
        current_optimizer.zero_grad(set_to_none=True)
        loss = loss_for(current)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in current.parameters())
        current_optimizer.step()
        return float(loss.detach())

    initial_loss = float(loss_for(model).detach())
    for _ in range(60):
        step(model, optimizer)
    model.eval()
    final_loss = float(loss_for(model).detach())
    assert final_loss < initial_loss * 0.25
    expected_logits = model(inputs)[0].detach()
    model.train()

    checkpoint_path = tmp_path / "toy-checkpoint.pt"
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(), "config": asdict(config), "step": 60,
    }, checkpoint_path)
    uninterrupted_loss = step(model, optimizer)

    state = torch.load(checkpoint_path, weights_only=True)
    restored = CausalSLM(ModelConfig(**state["config"]))
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.02)
    restored.load_state_dict(state["model"])
    restored_optimizer.load_state_dict(state["optimizer"])
    restored.eval()
    torch.testing.assert_close(restored(inputs)[0], expected_logits, rtol=0, atol=0)
    restored.train()
    torch.set_rng_state(state["rng"])
    resumed_loss = step(restored, restored_optimizer)
    assert resumed_loss == uninterrupted_loss
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    summary = {
        "device": "cpu", "steps": 60, "initial_loss": initial_loss,
        "final_loss": final_loss, "checkpoint_resume_matches": True,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
