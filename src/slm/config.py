from dataclasses import dataclass

@dataclass
class ModelConfig:
    block_size: int
    d_model: int
    d_ffn: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_positional_embed: int
    rmsnorm_eps: float
    rope_theta: float
    dropout: float
    vocab_size: int
    activation: str
    pad_token_id: int
    tie_word_embeddings: bool

    def __post_init__(self) -> None:
        """Reject configurations that cannot form valid attention heads."""
        for name in ('block_size', 'd_model', 'd_ffn', 'n_layers', 'n_heads', 'n_kv_heads', 'vocab_size'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.d_model % self.n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        if self.n_heads % self.n_kv_heads:
            raise ValueError('n_heads must be divisible by n_kv_heads')
        if (self.d_model // self.n_heads) % 2:
            raise ValueError('RoPE requires an even attention head dimension')
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError('dropout must be between 0 and 1')
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError('pad_token_id must be within the vocabulary')
        if self.rope_theta <= 0 or self.rmsnorm_eps <= 0:
            raise ValueError('rope_theta and rmsnorm_eps must be positive')
