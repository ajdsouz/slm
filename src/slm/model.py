"""Decoder-only language model and autoregressive sampling."""

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int, Int32, Int64, Shaped

from .config import ModelConfig
from .layers import DecoderLayer, RMSNorm, RoPE


class SLModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        """Build token embeddings, decoder layers and the final normalization."""
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_token_id
        )
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed_tokens.weight[config.pad_token_id].zero_()
        self.layers = nn.ModuleList(
            [DecoderLayer(config, layer_idx) for layer_idx in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.rmsnorm_eps)
        self.rotary_emb = RoPE(config)

    def forward(
        self,
        input_ids: Int32[Tensor, "batch sequence"] | Int64[Tensor, "batch sequence"],
        attention_mask: Shaped[Tensor, "batch sequence"] | None = None,
    ) -> Float[Tensor, "batch sequence d_model"]:
        """Encode integer token IDs; zero mask entries identify padding."""
        batch_size, sequence_length = input_ids.shape
        if not 1 <= sequence_length <= self.config.block_size:
            raise ValueError(
                f"Sequence length must be between 1 and {self.config.block_size}, "
                f"got {sequence_length}"
            )
        x = self.embed_tokens(input_ids)
        if attention_mask is None:
            position_ids = torch.arange(sequence_length, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        else:
            position_ids = (attention_mask != 0).long().cumsum(dim=-1) - 1
            position_ids = position_ids.clamp_min(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, attention_mask, position_embeddings)
        return self.norm(x)


class CausalSLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        """Add a vocabulary projection, optionally sharing the embedding weights."""
        super().__init__()
        self.config = config
        self.model = SLModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Int32[Tensor, "batch sequence"] | Int64[Tensor, "batch sequence"],
        attention_mask: Shaped[Tensor, "batch sequence"] | None = None,
    ) -> tuple[
        Float[Tensor, "batch sequence vocab_size"],
        Float[Tensor, "batch sequence d_model"],
    ]:
        """Return vocabulary logits and hidden states without shifting labels."""
        hidden_state = self.model(input_ids, attention_mask)
        return self.lm_head(hidden_state), hidden_state

    @torch.no_grad()
    def generate(
        self,
        input_ids: Int32[Tensor, "batch sequence"] | Int64[Tensor, "batch sequence"],
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> Int[Tensor, "batch generated_sequence"]:
        """Sample from unpadded prompts using at most block_size context tokens.

        Finished rows receive EOS until all rows finish or the token budget is
        exhausted. The caller's training/evaluation mode is restored afterwards.
        """
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError('Generation requires a nonempty batch and prompt')
        if max_new_tokens < 0:
            raise ValueError('max_new_tokens must be nonnegative')
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        if top_k is not None and not 1 <= top_k <= self.config.vocab_size:
            raise ValueError('top_k must be between 1 and vocab_size')
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError('eos_token_id must be within the vocabulary')

        was_training = self.training
        self.eval()
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        try:
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.config.block_size:]
                logits, _ = self(context)
                next_token_logits = logits[:, -1, :] / temperature
                if top_k is not None:
                    cutoff = torch.topk(next_token_logits, top_k).values[:, -1:]
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < cutoff, float('-inf')
                    )
                probabilities = F.softmax(next_token_logits, dim=-1)
                next_tokens = torch.multinomial(probabilities, num_samples=1)
                if eos_token_id is not None:
                    next_tokens = next_tokens.masked_fill(finished[:, None], eos_token_id)
                    finished = finished | (next_tokens[:, 0] == eos_token_id)
                input_ids = torch.cat((input_ids, next_tokens), dim=-1)
                if eos_token_id is not None and bool(finished.all()):
                    break
        finally:
            self.train(was_training)
        return input_ids
