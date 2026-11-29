from .functional import merge_heads, split_heads, attention, apply_rope, maybe_autocast, repeat_kv
from .config import ModelConfig

from collections.abc import Callable
from typing import Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int, Shaped

# TODO create BaseConfig / ModelConfig that each model's config inherits from to get rid of Union[...]

ACT2FN = {
    'relu': nn.ReLU,
    'leakyrelu': nn.LeakyReLU,
    'silu': nn.SiLU,
    'tanh': nn.Tanh,
    'gelu': nn.GELU,
}

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(
        self, hidden_states: Float[torch.Tensor, "*batch d_model"]
    ) -> Float[torch.Tensor, "*batch d_model"]:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        """
        Implements MLP in Qwen2.5 / Qwen3

        Args:
            config (ModelConfig): Model Config
        """
        super().__init__()
        self.up_proj: nn.Linear = nn.Linear(in_features=config.d_model, out_features=config.d_ffn, bias=False)
        self.gate_proj: nn.Linear = nn.Linear(in_features=config.d_model, out_features=config.d_ffn, bias=False)
        self.down_proj: nn.Linear = nn.Linear(in_features=config.d_ffn, out_features=config.d_model, bias=False)
        self.activation: nn.Module = ACT2FN[config.activation]()

    def forward(
        self, x: Float[torch.Tensor, "*batch d_model"]
    ) -> Float[torch.Tensor, "*batch d_model"]:
        x, swish = self.up_proj(x), self.activation(self.gate_proj(x))
        down_proj = self.down_proj(x * swish)
        return down_proj
    
class RoPE(nn.Module):
    frequency_indices: torch.Tensor

    def __init__(self, config: ModelConfig) -> None:
        """
        Implements Rotary Position Embeddings for Qwen2.5 / Qwen3

        Args:
            config (ModelConfig): Model Config
        """
        super().__init__()
        self.base = config.rope_theta
        self.dim = config.d_model // config.n_heads
        # Integer indices survive model.half()/bfloat16() without rounding.
        self.register_buffer(
            "frequency_indices", torch.arange(0, self.dim, 2, dtype=torch.int64), persistent=False
        )

    @torch.no_grad()
    def forward(
        self,
        x: Float[torch.Tensor, "..."],
        position_ids: Int[torch.Tensor, "batch sequence"],
    ) -> tuple[
        Float[torch.Tensor, "batch sequence d_head"],
        Float[torch.Tensor, "batch sequence d_head"],
    ]:
        """Return cosine and sine values for the supplied positions.

        Args:
            x: Reference tensor supplying the output dtype and device.
            position_ids: Integer positions with shape [batch, sequence].
                A single row can supply positions shared by a larger batch.

        Returns:
            Cosine and sine tensors with shape [batch, sequence, d_head].
        """

        with maybe_autocast(device_type=x.device.type, enabled=False):
            indices = self.frequency_indices.to(device=x.device, dtype=torch.float32)
            inv_freq = 1.0 / (self.base ** (indices / self.dim))
            expanded_inv_freq = inv_freq[None, :, None].expand(position_ids.shape[0], -1, -1)
            expanded_position_ids = position_ids[:, None, :].to(device=x.device, dtype=torch.float32)
            freqs = (expanded_inv_freq @ expanded_position_ids).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(x.dtype), sin.to(x.dtype)
        

class Attention(nn.Module):
    """
    QwenAttention block 
    Uses Grouped Query Attention with config.n_heads // config.n_kv_heads groups
    """
    causal_mask: torch.Tensor

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_groups = config.n_heads // config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads # 896 // 14 = 64
        self.q_proj = nn.Linear(in_features=config.d_model, out_features=(config.n_heads * self.head_dim), bias=True) # 896-896
        self.k_proj = nn.Linear(in_features=config.d_model, out_features=(config.n_kv_heads * self.head_dim), bias=True) # 896 - 128
        self.v_proj = nn.Linear(in_features=config.d_model, out_features=(config.n_kv_heads * self.head_dim), bias=True) # 896 - 128
        self.o_proj = nn.Linear(in_features=(config.n_heads * self.head_dim), out_features=config.d_model, bias=False) # 896 - 896
        self.register_buffer(
            "causal_mask", 
            torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size),
            persistent=False
                )

    def forward(
            self,
            hidden_states: Float[torch.Tensor, "batch sequence d_model"],
            mask: Shaped[torch.Tensor, "#batch #sequence"] | None,
            position_embeddings: tuple[
                Float[torch.Tensor, "#batch #sequence #{self.head_dim}"],
                Float[torch.Tensor, "#batch #sequence #{self.head_dim}"],
            ],
    ) -> Float[torch.Tensor, "batch sequence d_model"]:
        """Apply grouped-query attention with rotary position embeddings.

        Args:
            hidden_states: Token representations with shape [batch, sequence, d_model].
            mask: Optional padding mask; zero blocks a key position.
            position_embeddings: RoPE cosine and sine tensors, each broadcastable
                to [batch, sequence, head_dim].

        Returns:
            Attention output with the same shape as hidden_states.
        """
        B, T, C = hidden_states.size()
        if not 1 <= T <= self.config.block_size:
            raise ValueError(f"Sequence length must be between 1 and {self.config.block_size}, got {T}")
        query = split_heads(self.q_proj(hidden_states), n_heads=self.n_heads) # [b, s, 896] -> [b, s, 14, 64] -> [b, 14, s, 64]
        key = split_heads(self.k_proj(hidden_states), n_heads=self.n_kv_heads) # [b, s, 128] -> [b, s, 2, 64] -> [b, 2, s, 64]
        value = split_heads(self.v_proj(hidden_states), n_heads=self.n_kv_heads) # [b, s, 128] -> [b, s, 2, 64] -> [b, 2, s, 64]
        cos, sin = position_embeddings
        query, key = apply_rope(q=query, k=key, cos=cos, sin=sin)
        key = repeat_kv(key, n_rep=self.n_groups)
        value = repeat_kv(value, n_rep=self.n_groups)

        attn_mask = self.causal_mask[:, :, :T, :T]
        if mask is not None:
            attn_mask = attn_mask * mask.unsqueeze(1).unsqueeze(2)

        dropout = self.config.dropout if self.training else 0.0
        attention_scores, _ = attention(query=query, key=key, value=value, mask=attn_mask, dropout=dropout)
        attention_output = merge_heads(attention_scores)
        attention_output = self.o_proj(attention_output)
        return attention_output

class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        """
        Qwen2.5 Decoder layer

        Args:
            config (ModelConfig): Model Config
            layer_idx (int): index of layer to be used for caching
        """
        super().__init__()
        self.config = config
        self.self_attn = Attention(config=config, layer_idx=layer_idx)
        self.mlp = MLP(config=config)
        self.input_layernorm = RMSNorm(hidden_size=config.d_model, eps=config.rmsnorm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size=config.d_model, eps=config.rmsnorm_eps)

    def forward(self,
                x: Float[torch.Tensor, "batch sequence d_model"],
                mask: Shaped[torch.Tensor, "#batch #sequence"] | None = None,  # Would love to use a PrefixLM mask. for now I will make a workaround.
                # position_ids: torch.LongTensor | None = None,         # for now, we initialize it from 0 ... len(seq) - 1
                # past_key_values: Cache | None = None,                 # for now, we dont use a cache
                # use_cache: bool | None = False,                       # same as before
                # cache_position: torch.LongTensor | None = None,       # same as before
                position_embedding: tuple[
                    Float[torch.Tensor, "#batch #sequence #{self.self_attn.head_dim}"],
                    Float[torch.Tensor, "#batch #sequence #{self.self_attn.head_dim}"],
                ] | None = None
                ) -> Float[torch.Tensor, "batch sequence d_model"]:
        """Apply attention and the MLP with residual connections.

        Args:
            x: Token representations with shape [batch, sequence, d_model].
            mask: Optional padding mask; zero blocks a key position.
            position_embedding: RoPE cosine and sine tensors. The current
                attention implementation requires this tuple even though the
                existing signature defaults to None.

        Returns:
            Updated token representations with the same shape as x.
        """
        
        # TODO: Experiment with PrefixLM masking (stage 1) and then with block sparse attention
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, mask, position_embedding)
        x = x + residual
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = x + residual
        return x
