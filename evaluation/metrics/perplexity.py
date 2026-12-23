"""Perplexity and language-model metrics."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F


def perplexity_from_loss(loss: float) -> float:
    """Perplexity from cross-entropy loss, capped to avoid overflow."""
    return math.exp(min(float(loss), 20.0))


def validation_perplexity(
    model,
    val_loader,
    device,
    ignore_index: int = -100,
) -> float:
    """Compute average validation perplexity over a dataloader."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
                reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += (targets != ignore_index).sum().item()
    if total_tokens == 0:
        return float("nan")
    avg_loss = total_loss / total_tokens
    return perplexity_from_loss(avg_loss)
