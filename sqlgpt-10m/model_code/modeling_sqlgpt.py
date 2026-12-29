\
\
\
\
\
\
\
\
\
   

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class GPTConfig:
\
\
\
\
\
\
\
\
\
\
\
\
       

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
                                                                                  

    def forward(self, x: torch.Tensor) -> torch.Tensor:              
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LN(nn.Module):
\
\
\
\
       

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.s = nn.Parameter(torch.ones(d))
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:              
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.s * (x - mean) / torch.sqrt(var + self.eps) + self.b


class FF(nn.Module):
                                                                       

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.emb_dim, 4 * config.emb_dim),
            GELU(),
            nn.Linear(4 * config.emb_dim, config.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:              
        return self.net(x)


class Attn(nn.Module):
\
\
\
\
       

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
                                                                                  
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(config.context_length, config.context_length), 1),
        )
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:              
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.h, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.h, self.hd).transpose(1, 2)
        s = q @ k.transpose(2, 3)
                                                               
        s.masked_fill_(self.mask.bool()[:t, :t], -float("inf"))
        w = torch.softmax(s / math.sqrt(self.hd), dim=-1)
        w = self.drop(w)
        c = (w @ v).transpose(1, 2).contiguous().view(b, t, self.h * self.hd)
        return self.out(c)


class Block(nn.Module):
                                                                           

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.att = Attn(config)
        self.ff = FF(config)
        self.n1 = LN(config.emb_dim)
        self.n2 = LN(config.emb_dim)
        self.do = nn.Dropout(config.drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:              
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
\
\
\
\
\
\
\
       

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok = nn.Embedding(config.vocab_size, config.emb_dim)
        self.pos = nn.Embedding(config.context_length, config.emb_dim)
        self.do = nn.Dropout(config.drop_rate)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        self.fn = LN(config.emb_dim)
        self.head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:              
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
\
\
\
\
\
           
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok.weight.numel() + self.pos.weight.numel()
        return total
