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
\
\
   

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from .modeling_sqlgpt import GPT, GPTConfig
from .tokenizer import SQLTokenizer
from .utils import get_device


@dataclass
class CheckpointInfo:
                                                                   

    path: str
    schema: str                      
    has_config: bool
    config: Optional[GPTConfig]
    has_metadata: bool
    metadata: Dict[str, Any] = field(default_factory=dict)
    state_dict_keys: Tuple[str, ...] = field(default_factory=tuple)
    num_state_dict_tensors: int = 0
    sha256: Optional[str] = None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _config_from_dict(c: Dict[str, Any]) -> GPTConfig:
    return GPTConfig(
        vocab_size=int(c.get("vocab_size", 50257)),
        context_length=int(c.get("context_length", 512)),
        emb_dim=int(c.get("emb_dim", 288)),
        n_heads=int(c.get("n_heads", 6)),
        n_layers=int(c.get("n_layers", 6)),
        drop_rate=float(c.get("drop_rate", 0.1)),
        qkv_bias=bool(c.get("qkv_bias", False)),
    )


def inspect_checkpoint(path: str) -> CheckpointInfo:
\
\
\
\
\
       
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(
            f"Checkpoint at {path} is not a dict (got {type(ckpt).__name__}); "
            "cannot recover SQLGPT state."
        )

    keys = set(ckpt.keys())
    has_config = "c" in keys
    has_metadata = "r" in keys
    state_dict = ckpt.get("m", {})

    if has_config:
        schema = "final"
        config = _config_from_dict(ckpt["c"])
        metadata = ckpt.get("r", {}) or {}
    elif "o" in keys or "sc" in keys or "e" in keys:
        schema = "epoch"
        config = None
        metadata = {
            k: ckpt[k]
            for k in ("e", "tr", "val")
            if k in ckpt
        }
    else:
        schema = "unknown"
        config = None
        metadata = {}

    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Checkpoint 'm' entry at {path} is not a state_dict dict "
            f"(got {type(state_dict).__name__})."
        )

    return CheckpointInfo(
        path=path,
        schema=schema,
        has_config=has_config,
        config=config,
        has_metadata=has_metadata,
        metadata=metadata,
        state_dict_keys=tuple(state_dict.keys()),
        num_state_dict_tensors=len(state_dict),
        sha256=_sha256(path),
    )


def load_checkpoint(
    path: str,
    device: str = "cpu",
    config: Optional[GPTConfig] = None,
    strict: bool = True,
) -> Tuple[GPT, CheckpointInfo]:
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
\
\
\
\
\
\
       
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    info = inspect_checkpoint(path)

                            
    if config is None:
        if info.config is not None:
            config = info.config
        else:
            raise ValueError(
                f"Checkpoint {path} does not carry a model config (schema "
                f"'{info.schema}') and no config was passed. Provide a "
                "GPTConfig matching the checkpoint architecture."
            )

                                          
    model = GPT(config)
    state_dict = torch.load(path, map_location="cpu", weights_only=False).get("m", {})

                                            
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = model_keys - ckpt_keys
    unexpected = ckpt_keys - model_keys
    if missing or unexpected:
        msgs = []
        if missing:
            msgs.append(f"missing keys in checkpoint: {sorted(missing)}")
        if unexpected:
            msgs.append(f"unexpected keys in checkpoint: {sorted(unexpected)}")
        raise RuntimeError(
            f"State_dict incompatibility for {path}: " + "; ".join(msgs)
        )

    model.load_state_dict(state_dict, strict=strict)
    model.to(get_device(prefer_cuda=(device == "cuda")))
    model.eval()
    return model, info


def load_tokenizer_for_checkpoint(
    tokenizer_assets_dir: Optional[str] = None,
) -> SQLTokenizer:
\
\
\
\
\
       
    if tokenizer_assets_dir and os.path.isdir(tokenizer_assets_dir):
        return SQLTokenizer.load_pretrained(tokenizer_assets_dir)
    return SQLTokenizer.from_tiktoken()
