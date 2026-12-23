"""Checkpoint loading for SQLGPT.

Supports both checkpoint schemas found in the wild:

* **Final-checkpoint schema** (keys ``m``, ``c``, ``r``):
    ``m`` = model state_dict, ``c`` = config dict, ``r`` = results metadata.
* **Epoch-checkpoint schema** (keys ``m``, ``o``, ``sc``, ``e``, ``tr``, ``val``):
    ``m`` = model state_dict, ``o`` = optimizer state, ``sc`` = scheduler state,
    ``e`` = epoch, ``tr`` = train loss, ``val`` = validation loss.

Only trusted local files should be loaded. We use ``torch.load`` with
``weights_only=False`` because the original checkpoints pickle arbitrary Python
objects (config dicts, optimizer/scheduler state). The caller is responsible for
only loading files they trust.
"""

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
    """Descriptive information recovered from a checkpoint file."""

    path: str
    schema: str  # "final" or "epoch"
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
    """Inspect a checkpoint file without building a model.

    Returns a :class:`CheckpointInfo` describing the schema, config (if any),
    metadata (if any), and state_dict shape. Safe to call on large files — it
    only loads the pickle metadata, not the model onto GPU.
    """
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
    """Load a SQLGPT model from a checkpoint file.

    Args:
        path: Path to the ``.pt`` checkpoint.
        device: ``"cpu"`` or ``"cuda"``.
        config: Optional model config. If not provided and the checkpoint
            carries a ``c`` key, it is recovered from the checkpoint. Required
            for epoch-schema checkpoints that lack ``c``.
        strict: Whether to strictly enforce state_dict key matching.

    Returns:
        ``(model, info)`` where ``model`` is an instantiated :class:`GPT` with
        weights loaded, and ``info`` is a :class:`CheckpointInfo`.

    Raises:
        FileNotFoundError: if the checkpoint does not exist.
        ValueError: if config cannot be determined or is incompatible.
        RuntimeError: if state_dict loading fails.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    info = inspect_checkpoint(path)

    # Resolve configuration.
    if config is None:
        if info.config is not None:
            config = info.config
        else:
            raise ValueError(
                f"Checkpoint {path} does not carry a model config (schema "
                f"'{info.schema}') and no config was passed. Provide a "
                "GPTConfig matching the checkpoint architecture."
            )

    # Build model on CPU first, then move.
    model = GPT(config)
    state_dict = torch.load(path, map_location="cpu", weights_only=False).get("m", {})

    # Validate compatibility before loading.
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
    """Load the tokenizer matching the released SQLGPT checkpoints.

    The checkpoints were trained with tiktoken's GPT-2 encoding. If a local
    tokenizer assets directory is provided (from :meth:`SQLTokenizer.save_pretrained`),
    load from it; otherwise fall back to ``tiktoken.get_encoding("gpt2")``.
    """
    if tokenizer_assets_dir and os.path.isdir(tokenizer_assets_dir):
        return SQLTokenizer.load_pretrained(tokenizer_assets_dir)
    return SQLTokenizer.from_tiktoken()
