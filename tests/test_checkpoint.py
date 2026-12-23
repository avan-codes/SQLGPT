"""Unit tests for checkpoint loading."""

import os
import pytest
import torch

from sqlgpt.checkpoint import inspect_checkpoint, load_checkpoint, CheckpointInfo
from sqlgpt.modeling_sqlgpt import GPTConfig
from sqlgpt.tokenizer import SQLTokenizer


# Paths to real checkpoints (extracted for inspection). Adjust if moved.
CHECKPOINT_DIR = os.environ.get(
    "SQLGPT_CKPT_DIR",
    "/home/pranjal/.hermes/cache/scratch/sqlgpt_models/SQL_GPT_Models",
)

EXISTING_CKPTS = [
    os.path.join(CHECKPOINT_DIR, f)
    for f in [
        "10M_inst.pt",
        "15M_inst.pt",
        "30M_inst.pt",
        "10M_pretrained_e10.pt",
        "15M_pretrained_e10.pt",
        "30M_pretrained_e5.pt",
    ]
    if os.path.exists(os.path.join(CHECKPOINT_DIR, f))
]


@pytest.mark.skipif(not EXISTING_CKPTS, reason="No real checkpoints available")
@pytest.mark.parametrize("ckpt_path", EXISTING_CKPTS)
def test_inspect_checkpoint(ckpt_path):
    info = inspect_checkpoint(ckpt_path)
    assert isinstance(info, CheckpointInfo)
    assert info.schema in ("final", "epoch", "unknown")
    assert info.num_state_dict_tensors > 0
    assert info.sha256 is not None and len(info.sha256) == 64


@pytest.mark.skipif(not EXISTING_CKPTS, reason="No real checkpoints available")
@pytest.mark.parametrize("ckpt_path", EXISTING_CKPTS)
def test_load_checkpoint_cpu(ckpt_path):
    model, info = load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(model, torch.nn.Module)
    model.eval()
    # Forward smoke test with a tiny input.
    with torch.no_grad():
        idx = torch.randint(0, model.config.vocab_size, (1, 4))
        logits = model(idx)
    assert logits.shape == (1, 4, model.config.vocab_size)


@pytest.mark.skipif(not EXISTING_CKPTS, reason="No real checkpoints available")
def test_epoch_schema_checkpoint_requires_config():
    # Epoch-schema checkpoints lack 'c'; must pass config explicitly.
    epoch_ckpts = [p for p in EXISTING_CKPTS if "inst_e" in p or "pretrained_e" in p]
    if not epoch_ckpts:
        pytest.skip("No epoch-schema checkpoints available")
    ckpt_path = epoch_ckpts[0]
    info = inspect_checkpoint(ckpt_path)
    assert info.schema == "epoch"
    with pytest.raises(ValueError):
        load_checkpoint(ckpt_path, device="cpu")  # no config -> should raise

    # With config it should work.
    model, info2 = load_checkpoint(
        ckpt_path, device="cpu", config=GPTConfig()
    )
    assert model is not None


def test_missing_checkpoint_raises():
    with pytest.raises(FileNotFoundError):
        load_checkpoint("/nonexistent/path/SQLGPT.pt", device="cpu")


def test_tokenizer_load_pretrained(tmp_path):
    tok = SQLTokenizer.from_tiktoken()
    saved = tok.save_pretrained(str(tmp_path))
    assert "tokenizer_config.json" in saved
    tok2 = SQLTokenizer.load_pretrained(str(tmp_path))
    assert tok2.vocab_size == tok.vocab_size
    assert tok2.eos == tok.eos
