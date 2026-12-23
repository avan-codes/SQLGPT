"""SQLGPT evaluation metrics."""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def normalize_sql(
    sql: str,
    lowercase: bool = False,
    collapse_whitespace: bool = True,
    strip_semicolon: bool = True,
) -> str:
    """Normalize a predicted SQL string for comparison.

    Semantics-preserving transformations only:
      - strip trailing/leading whitespace
      - collapse internal whitespace (optional)
      - strip a single trailing semicolon (optional)
      - optional lowercasing (NOT recommended — changes string values/identifiers)

    String literals and identifiers are deliberately NOT altered unless
    `lowercase=True` is explicitly requested.
    """
    s = sql.strip()
    if collapse_whitespace:
        s = re.sub(r"\s+", " ", s)
    if strip_semicolon:
        s = re.sub(r";\s*$", "", s)
    if lowercase:
        s = s.lower()
    return s


def exact_match(
    predictions: List[str],
    references: List[str],
    normalize: bool = True,
) -> float:
    """Exact Match Accuracy: fraction of predictions equal to references
    after optional normalization."""
    if not predictions:
        return 0.0
    matches = 0
    for pred, ref in zip(predictions, references):
        p = normalize_sql(pred) if normalize else pred
        r = normalize_sql(ref) if normalize else ref
        if p == r:
            matches += 1
    return matches / len(predictions)


def empty_output_rate(predictions: List[str]) -> float:
    if not predictions:
        return 0.0
    empty = sum(1 for p in predictions if not p.strip())
    return empty / len(predictions)


def truncated_output_rate(
    predictions: List[str],
    max_new_tokens: Optional[int] = None,
    eos_token: str = "<|endoftext|>",
) -> float:
    """Fraction of outputs that end without an EOS token (possibly truncated)."""
    if not predictions:
        return 0.0
    truncated = 0
    for p in predictions:
        stripped = p.strip()
        if not stripped:
            continue
        if eos_token not in stripped:
            truncated += 1
    return truncated / len(predictions)


def invalid_sql_rate(predictions: List[str]) -> float:
    """Fraction of outputs that do not begin with a SQL keyword."""
    if not predictions:
        return 0.0
    sql_starts = ("SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "CREATE", "DROP")
    invalid = 0
    for p in predictions:
        s = p.strip().upper()
        if not s or not s.startswith(sql_starts):
            invalid += 1
    return invalid / len(predictions)


def perplexity_from_loss(loss: float) -> float:
    """Perplexity from cross-entropy loss, capped to avoid overflow."""
    return math.exp(min(loss, 20.0))


def bleu_score(predictions: List[str], references: List[str]) -> float:
    """Corpus-level BLEU using sacrebleu if available, else a simple fallback."""
    try:
        import sacrebleu  # type: ignore

        return sacrebleu.corpus_bleu(predictions, [references]).score / 100.0
    except Exception:
        pass
    # Fallback: character-overlap similarity (not true BLEU).
    if not predictions:
        return 0.0
    total = 0.0
    for pred, ref in zip(predictions, references):
        pset = set(pred.split())
        rset = set(ref.split())
        if not rset:
            continue
        total += len(pset & rset) / len(rset)
    return total / len(predictions)
