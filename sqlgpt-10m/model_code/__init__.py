"""SQLGPT — custom autoregressive GPT for natural-language-to-SQL generation.

Public API:
    from sqlgpt import SQLGPT
    model = SQLGPT.from_pretrained(checkpoint_path="SQLGPT_10M.pt", device="cpu")
    sql = model.generate(question="...", schema="...")
"""

from .modeling_sqlgpt import GPT, GPTConfig, Block, Attn, FF, LN, GELU
from .tokenizer import SQLTokenizer
from .checkpoint import load_checkpoint, CheckpointInfo
from .inference import SQLGPT

__version__ = "0.1.0"
__all__ = [
    "GPT",
    "GPTConfig",
    "Block",
    "Attn",
    "FF",
    "LN",
    "GELU",
    "SQLTokenizer",
    "load_checkpoint",
    "CheckpointInfo",
    "SQLGPT",
]
