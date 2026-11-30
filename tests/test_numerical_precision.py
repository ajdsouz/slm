"""Numerical regressions for lower-precision model execution."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from slm.config import ModelConfig
from slm.functional import attention
from slm.layers import RMSNorm, RoPE


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_fp16_attention_handles_large_finite_scores(
    autocast: bool, masked: bool,
) -> None:
    dtype = torch.float32 if autocast else torch.float16
    q = torch.full((1, 2, 4), 1000.0, dtype=dtype, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[[False, False], [True, True]]]) if masked else None
    context = torch.autocast("cpu", dtype=torch.float16) if autocast else nullcontext()

    with context:
        actual, _ = attention(q, k, v, mask=mask)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    torch.testing.assert_close(actual, expected)
    actual.float().square().sum().backward()
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("restore_float32", [False, True])
def test_rope_frequencies_survive_module_dtype_conversion(
    dtype: torch.dtype, restore_float32: bool,
) -> None:
    config = ModelConfig(
        block_size=8192, d_model=64, d_ffn=128, n_layers=1,
        n_heads=1, n_kv_heads=1, max_positional_embed=8192,
        rmsnorm_eps=1e-6, rope_theta=10000.0, dropout=0.0,
        vocab_size=32, activation="silu", pad_token_id=0,
        tie_word_embeddings=True,
    )
    reference = RoPE(config)
    converted = RoPE(config).to(dtype=dtype)
    if restore_float32:
        converted.float()
    x = torch.zeros(1, 3, config.d_model, dtype=dtype)
    positions = torch.tensor([[100, 1024, 4096]])

    expected = reference(x, positions)
    actual = converted(x, positions)
    for output, target in zip(actual, expected):
        torch.testing.assert_close(output, target, rtol=0, atol=0)


def test_rmsnorm_does_not_hide_nonfinite_activations() -> None:
    layer = RMSNorm(4)
    inputs = torch.tensor([[float("nan"), 1.0, 2.0, 3.0]])
    assert not torch.isfinite(layer(inputs)).all()
