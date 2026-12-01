"""Pack saved tokenized documents into resumable next-token batches."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


@runtime_checkable
class TokenRows(Protocol):
    """The row access needed from a memory-mapped Hugging Face Dataset."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Mapping[str, object]: ...


@dataclass
class PackingState:
    """Next unread document/token and the previous window's last token."""

    row: int = 0
    offset: int = 0
    carry: list[int] = field(default_factory=list)


class PackedTokenDataset(IterableDataset[dict[str, Tensor]]):
    """Read documents sequentially, separating them with EOS when needed.

    Windows overlap by one token so every adjacent pair is scored once. The
    final short window is padded; its padded targets are -100. Documents may
    attend across EOS within a window. Only one document and one window are
    held in memory. Use num_workers=0 to checkpoint the exact consumed cursor.
    Each new iterator starts at the beginning, or at the last explicitly loaded
    state. Iterating validation data therefore always uses the same prefix.
    """

    def __init__(
        self, rows: TokenRows, *, block_size: int, vocab_size: int,
        pad_token_id: int, eos_token_id: int,
    ) -> None:
        super().__init__()
        if block_size < 1 or vocab_size < 1:
            raise ValueError("block_size and vocab_size must be positive")
        if not all(0 <= token < vocab_size for token in (pad_token_id, eos_token_id)):
            raise ValueError("Special token IDs must be within the vocabulary")
        self.rows = rows
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self._start = PackingState()
        self._state = PackingState()

    def state_dict(self) -> dict[str, object]:
        """Return a detached cursor, safe to save after a consumed batch."""
        return asdict(self._state)

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Set the starting cursor of the next iterator."""
        row, offset, carry = state["row"], state["offset"], state["carry"]
        if (not isinstance(row, int) or not 0 <= row <= len(self.rows)
                or not isinstance(offset, int) or offset < 0
                or not isinstance(carry, list) or len(carry) > 1
                or any(type(t) is not int or not 0 <= t < self.vocab_size for t in carry)
                or (row == len(self.rows) and offset != 0)):
            raise ValueError("Invalid packing cursor")
        self._start = PackingState(row, offset, list(carry))
        self._state = deepcopy(self._start)

    def reset(self) -> None:
        """Start the next iterator at the first document."""
        self._start = PackingState()
        self._state = PackingState()

    def signature(self) -> dict[str, object]:
        """Identify the dataset and packing settings for checkpoint checks."""
        return {
            "rows": len(self.rows), "fingerprint": getattr(self.rows, "_fingerprint", None),
            "block_size": self.block_size, "vocab_size": self.vocab_size,
            "pad_token_id": self.pad_token_id, "eos_token_id": self.eos_token_id,
        }

    def _example(self, tokens: list[int]) -> dict[str, Tensor]:
        count = len(tokens) - 1
        padding = self.block_size - count
        return {
            "input_ids": torch.tensor(tokens[:-1] + [self.pad_token_id] * padding, dtype=torch.long),
            "labels": torch.tensor(tokens[1:] + [-100] * padding, dtype=torch.long),
            "attention_mask": torch.tensor([True] * count + [False] * padding),
        }

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        if get_worker_info() is not None:
            raise ValueError("Resumable packing requires DataLoader num_workers=0")
        state = deepcopy(self._start)
        buffer = list(state.carry)
        self._state = deepcopy(state)
        while state.row < len(self.rows):
            tokens = self.rows[state.row]["input_ids"]
            if not isinstance(tokens, list) or any(
                type(t) is not int or not 0 <= t < self.vocab_size for t in tokens
            ):
                raise ValueError(f"Row {state.row}: input_ids must contain integer IDs in vocabulary")
            tokens = list(tokens)
            if tokens and tokens[-1] != self.eos_token_id:
                tokens.append(self.eos_token_id)
            if state.offset > len(tokens):
                raise ValueError("Packing cursor exceeds document length")
            while state.offset < len(tokens):
                count = min(self.block_size + 1 - len(buffer), len(tokens) - state.offset)
                buffer.extend(tokens[state.offset:state.offset + count])
                state.offset += count
                if len(buffer) == self.block_size + 1:
                    example = self._example(buffer)
                    buffer = buffer[-1:]
                    state.carry = list(buffer)
                    self._state = deepcopy(state)
                    yield example
            state.row += 1
            state.offset = 0
        self._state = PackingState(row=len(self.rows))
        if len(buffer) > 1:
            yield self._example(buffer)


def make_loader(dataset: PackedTokenDataset, batch_size: int) -> DataLoader:
    """Batch packed windows without prefetching or advancing model RNG."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=0, drop_last=False,
        generator=torch.Generator().manual_seed(0),
    )
