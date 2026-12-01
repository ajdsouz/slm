"""Token-level evaluation for causal language models."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EvaluationResult:
    """Mean token loss, perplexity and number of scored targets."""

    validation_loss: float
    perplexity: float
    num_tokens: int


def evaluate(
    model: nn.Module,
    batches: Iterable[Mapping[str, Tensor]],
    *,
    device: torch.device | str,
) -> EvaluationResult:
    """Evaluate next-token prediction without updating model parameters.

    Each batch contains aligned input_ids and next-token labels of shape
    (batch, sequence), plus an optional attention_mask of the same shape.
    Labels are int64; -100 marks targets excluded from the loss. Do not shift
    labels again. The caller places the model on device before evaluation.
    Aggregate loss over valid tokens, not batches, and restore the caller's
    training/evaluation mode even if evaluation fails.
    """
    was_training = model.training
    total_loss = 0.0
    total_tokens = 0
    model.eval()

    try:
        with torch.no_grad():
            for batch in batches:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attention_mask = batch.get("attention_mask")

                if input_ids.ndim != 2 or labels.shape != input_ids.shape:
                    raise ValueError("Expected aligned 2D inputs and labels.")

                if labels.dtype != torch.long:
                    raise TypeError("Labels must have dtype torch.long.")

                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                    if attention_mask.shape != input_ids.shape:
                        raise ValueError("Attention mask must match input_ids.")

                    labels = labels.masked_fill(attention_mask == 0, -100)

                num_tokens = int((labels != -100).sum().item())

                if num_tokens == 0:
                    continue

                logits, _ = model(
                    input_ids,
                    attention_mask=attention_mask,
                )

                if logits.ndim != 3 or logits.shape[:2] != labels.shape:
                    raise ValueError("Logits must match the label dimensions.")

                if logits.dtype in (torch.float16, torch.bfloat16):
                    logits = logits.float()

                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )

                total_loss += float(loss.item())
                total_tokens += num_tokens

        if total_tokens == 0:
            raise ValueError("No valid evaluation tokens.")

        mean_loss = total_loss / total_tokens

        if not math.isfinite(mean_loss):
            raise FloatingPointError("Non-finite validation loss.")

        try:
            perplexity = math.exp(mean_loss)
        except OverflowError:
            perplexity = math.inf

        return EvaluationResult(mean_loss, perplexity, total_tokens)

    finally:
        model.train(was_training)
