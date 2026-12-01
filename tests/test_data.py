"""Check token coverage, padding and resumable packing."""

from pathlib import Path

import pytest
import torch

from slm.data import PackedTokenDataset, make_loader


def dataset(rows: list[list[int]], block_size: int = 4) -> PackedTokenDataset:
    return PackedTokenDataset(
        [{"input_ids": row} for row in rows], block_size=block_size,
        vocab_size=16, pad_token_id=0, eos_token_id=9,
    )


def pairs(data: PackedTokenDataset) -> list[tuple[int, int]]:
    result = []
    for batch in data:
        result.extend((int(x), int(y)) for x, y in zip(batch["input_ids"], batch["labels"]) if y != -100)
    return result


@pytest.mark.parametrize("block_size", [1, 2, 4, 8])
def test_each_adjacent_pair_once(block_size: int) -> None:
    """Long documents and window boundaries neither drop nor duplicate targets."""
    data = dataset([[1, 2, 3, 4, 5, 6], [], [7, 8, 9], [10]], block_size)
    stream = [1, 2, 3, 4, 5, 6, 9, 7, 8, 9, 10, 9]
    assert pairs(data) == list(zip(stream[:-1], stream[1:]))
    assert pairs(data) == list(zip(stream[:-1], stream[1:]))


def test_final_window_padding_and_eos_equal_pad() -> None:
    data = PackedTokenDataset([{"input_ids": [1, 2]}], block_size=4, vocab_size=8, pad_token_id=0, eos_token_id=0)
    batch = next(iter(data))
    assert batch["input_ids"].tolist() == [1, 2, 0, 0]
    assert batch["labels"].tolist() == [2, 0, -100, -100]
    assert batch["attention_mask"].tolist() == [True, True, False, False]
    assert batch["labels"].dtype == torch.long


def test_resume_at_batch_boundary() -> None:
    rows = [[1, 2, 3, 4, 5, 6, 7], [8, 9], [10, 11, 12, 13]]
    original = dataset(rows)
    loader = iter(make_loader(original, 2))
    next(loader)
    cursor = original.state_dict()
    remaining = list(loader)
    restored = dataset(rows)
    restored.load_state_dict(cursor)
    resumed = list(make_loader(restored, 2))
    assert len(remaining) == len(resumed)
    for expected, actual in zip(remaining, resumed):
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("rows", [[], [[]], [[], []]])
def test_empty_documents(rows: list[list[int]]) -> None:
    assert list(dataset(rows)) == []


@pytest.mark.parametrize("token", [-1, 16, 1.5, True])
def test_bad_token_rejected(token: object) -> None:
    data = PackedTokenDataset([{"input_ids": [1, token]}], block_size=4, vocab_size=16, pad_token_id=0, eos_token_id=9)
    with pytest.raises(ValueError, match="integer IDs"):
        list(data)


def test_huggingface_saved_dataset(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    saved = datasets.DatasetDict({
        "train": datasets.Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5]]}),
        "test": datasets.Dataset.from_dict({"input_ids": [[6, 7]]}),
    })
    saved.save_to_disk(str(tmp_path / "tokens"))
    loaded = datasets.load_from_disk(str(tmp_path / "tokens"), keep_in_memory=False)
    data = PackedTokenDataset(loaded["train"], block_size=4, vocab_size=16, pad_token_id=0, eos_token_id=9)
    assert pairs(data) == [(1, 2), (2, 3), (3, 9), (9, 4), (4, 5), (5, 9)]
    assert data.signature()["fingerprint"] is not None
