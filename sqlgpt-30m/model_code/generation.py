"""Text generation for SQLGPT.

Implements the decoding methods used in the original notebook:
greedy sampling, temperature scaling, top-k filtering, and optional beam search.
Generation behavior is kept consistent with the original model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from .modeling_sqlgpt import GPT
from .tokenizer import SQLTokenizer


@dataclass
class GenerationConfig:
    max_new_tokens: int = 60
    temperature: float = 0.7
    top_k: int = 50
    top_p: Optional[float] = None
    beam_size: int = 1
    eos_token_id: int = 50256
    pad_token_id: int = 50256
    repetition_penalty: float = 1.0
    do_sample: bool = True


@dataclass
class GenerationOutput:
    sequence: torch.Tensor  # [1, seq_len] including input
    text: str
    num_new_tokens: int


def _top_k_top_p_filter(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """Filter a logits vector with top-k and/or nucleus (top-p) sampling."""
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        top_values, _ = torch.topk(logits, top_k, dim=-1)
        indices_to_remove = logits < top_values[..., -1:]
        logits = logits.masked_fill(indices_to_remove, -float("inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1
        )
        # Remove tokens with cumulative probability above top_p.
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep the first token above the threshold.
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            -1, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, -float("inf"))
    return logits


def generate(
    model: GPT,
    tokenizer: SQLTokenizer,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    device: str = "cpu",
) -> GenerationOutput:
    """Generate text autoregressively from a prompt.

    This mirrors ``generate_sql_response`` from the original notebook but with
    cleaner parameter handling and explicit config. Supports greedy/sampling
    (beam_size == 1) and beam search (beam_size > 1).

    Args:
        model: Trained :class:`GPT` in eval mode.
        tokenizer: :class:`SQLTokenizer` used to encode/decode.
        prompt: Input text (e.g. ``"Question: ...\nSQL:"`` or the
            ``"### Instruction:"`` / ``"### SQL:"`` format).
        config: Generation settings. Defaults to the notebook values.
        device: ``"cpu"`` or ``"cuda"``.

    Returns:
        A :class:`GenerationOutput` with the full token sequence and decoded
        text (prompt + generated continuation).
    """
    if config is None:
        config = GenerationConfig()
    model.eval()
    dev = torch.device(device)

    input_ids = tokenizer.encode(prompt)
    if len(input_ids) == 0:
        input_ids = [tokenizer.eos]
    sequence = torch.tensor([input_ids], device=dev)  # [1, seq]

    max_context = model.config.context_length

    if config.beam_size <= 1:
        generated = sequence
        for _ in range(config.max_new_tokens):
            context = generated[:, -max_context:]
            with torch.no_grad():
                logits = model(context)  # [1, t, vocab]
            next_token_logits = logits[:, -1, :] / config.temperature

            # Repetition penalty: discourage re-generating tokens already present.
            if config.repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    next_token_logits[:, token_id] /= config.repetition_penalty

            next_token_logits = _top_k_top_p_filter(
                next_token_logits, top_k=config.top_k, top_p=config.top_p
            )

            if config.do_sample:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            generated = torch.cat((generated, next_token), dim=1)
            if next_token.item() == config.eos_token_id:
                break

        text = tokenizer.decode(generated[0].tolist())
        return GenerationOutput(
            sequence=generated,
            text=text,
            num_new_tokens=int(generated.size(1) - sequence.size(1)),
        )

    # ---- Beam search ----
    beams: List[Tuple[torch.Tensor, float]] = [(sequence, 0.0)]
    for _ in range(config.max_new_tokens):
        candidates: List[Tuple[torch.Tensor, float]] = []
        for active_sequence, score in beams:
            context = active_sequence[:, -max_context:]
            with torch.no_grad():
                logits = model(context)
            log_probs = F.log_softmax(logits[:, -1, :] / config.temperature, dim=-1)
            top_log_probs, top_indices = torch.topk(
                log_probs, config.beam_size, dim=-1
            )
            for i in range(config.beam_size):
                token_index = top_indices[0, i].item()
                token_log_prob = top_log_probs[0, i].item()
                extended_seq = torch.cat(
                    (active_sequence, torch.tensor([[token_index]], device=dev)),
                    dim=1,
                )
                candidates.append((extended_seq, score + token_log_prob))
        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[
            : config.beam_size
        ]
        if any(
            active_seq[0, -1].item() == config.eos_token_id
            for active_seq, _ in beams
        ):
            break

    best_sequence = beams[0][0]
    text = tokenizer.decode(best_sequence[0].tolist())
    return GenerationOutput(
        sequence=best_sequence,
        text=text,
        num_new_tokens=int(best_sequence.size(1) - sequence.size(1)),
    )


# Backwards-compatible alias matching the notebook function name.
generate_sql_response = generate
