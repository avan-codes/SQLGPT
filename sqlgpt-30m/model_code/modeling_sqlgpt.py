"""SQLGPT model architecture.

This module preserves the original architecture from the SQLGPT training
notebook exactly: a decoder-only Transformer with learned absolute positional
embeddings, causal multi-head self-attention, a GELU feed-forward network,
pre-LayerNorm residual connections, and an untied linear language-modeling head.

No architectural changes are made relative to the original implementation.
All dimensions are configurable through :class:`GPTConfig`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class GPTConfig:
    """Configuration for the SQLGPT Transformer.

    Attributes:
        vocab_size: Size of the token vocabulary.
        context_length: Maximum sequence length the position embedding table
            can support. Inputs longer than this are truncated at generation.
        emb_dim: Embedding and hidden dimension.
        n_heads: Number of multi-head self-attention heads.
        n_layers: Number of Transformer blocks.
        drop_rate: Dropout probability applied after embeddings and after each
            sub-layer.
        qkv_bias: Whether the Q/K/V projections use bias terms.
    """

    vocab_size: int = 50257
    context_length: int = 512
    emb_dim: int = 288
    n_heads: int = 6
    n_layers: int = 6
    drop_rate: float = 0.1
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"emb_dim ({self.emb_dim}) must be divisible by n_heads "
                f"({self.n_heads})"
            )


class GELU(nn.Module):
    """GELU activation with the tanh approximation (matches original notebook)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LN(nn.Module):
    """Layer normalization with learnable scale and bias (pre-residual norm).

    Matches the custom ``LN`` from the original notebook: computes mean and
    variance over the last dimension with ``unbiased=False``.
    """

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.s = nn.Parameter(torch.ones(d))
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.s * (x - mean) / torch.sqrt(var + self.eps) + self.b


class FF(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.emb_dim, 4 * config.emb_dim),
            GELU(),
            nn.Linear(4 * config.emb_dim, config.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return self.net(x)


class Attn(nn.Module):
    """Causal multi-head self-attention.

    Uses separate Q/K/V/out projections, no QKV bias by default, and a
    registered upper-triangular causal mask buffer.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        d = config.emb_dim
        heads = config.n_heads
        assert d % heads == 0, "emb_dim must be divisible by n_heads"
        self.h = heads
        self.hd = d // heads
        self.wq = nn.Linear(d, d, bias=config.qkv_bias)
        self.wk = nn.Linear(d, d, bias=config.qkv_bias)
        self.wv = nn.Linear(d, d, bias=config.qkv_bias)
        self.drop = nn.Dropout(config.drop_rate)
        # Causal mask: upper triangle (excluding diagonal) set to -inf at forward.
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(config.context_length, config.context_length), 1),
        )
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.h, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.h, self.hd).transpose(1, 2)
        s = q @ k.transpose(2, 3)
        # Apply causal mask over the available sequence length.
        s.masked_fill_(self.mask.bool()[:t, :t], -float("inf"))
        w = torch.softmax(s / math.sqrt(self.hd), dim=-1)
        w = self.drop(w)
        c = (w @ v).transpose(1, 2).contiguous().view(b, t, self.h * self.hd)
        return self.out(c)


class Block(nn.Module):
    """Single Transformer block: pre-LN attention + pre-LN feed-forward."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.att = Attn(config)
        self.ff = FF(config)
        self.n1 = LN(config.emb_dim)
        self.n2 = LN(config.emb_dim)
        self.do = nn.Dropout(config.drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        s = x
        x = self.n1(x)
        x = self.att(x)
        x = self.do(x)
        x = x + s
        s = x
        x = self.n2(x)
        x = self.ff(x)
        x = self.do(x)
        x = x + s
        return x


class GPT(nn.Module):
    """Decoder-only autoregressive GPT for causal language modeling.

    Forward pass:
        idx (LongTensor, [batch, seq]) -> logits (FloatTensor, [batch, seq, vocab_size])

    The output projection head is *not* tied to the token embedding, matching
    the original implementation.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok = nn.Embedding(config.vocab_size, config.emb_dim)
        self.pos = nn.Embedding(config.context_length, config.emb_dim)
        self.do = nn.Dropout(config.drop_rate)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        self.fn = LN(config.emb_dim)
        self.head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # noqa: D401
        b, t = idx.shape
        if t > self.config.context_length:
            raise ValueError(
                f"Input sequence length {t} exceeds context_length "
                f"{self.config.context_length}. Truncate the input first."
            )
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        x = self.do(x)
        x = self.blocks(x)
        x = self.fn(x)
        return self.head(x)

    @torch.no_grad()
    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return the number of parameters.

        Args:
            non_embedding: If True, exclude the token and position embedding
                tables from the count (consistent with common GPT reporting).
        """
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok.weight.numel() + self.pos.weight.numel()
        return total
