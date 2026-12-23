"""Unit tests for SQLGPT model architecture and utilities."""

import pytest
import torch
import yaml

from sqlgpt.modeling_sqlgpt import GPT, GPTConfig, Block, Attn, FF, LN, GELU
from sqlgpt.tokenizer import SQLTokenizer
from sqlgpt.utils import set_seed, count_parameters, format_num_params


@pytest.fixture
def tiny_config():
    return GPTConfig(
        vocab_size=100,
        context_length=16,
        emb_dim=16,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        qkv_bias=False,
    )


def test_gelu_runs():
    gelu = GELU()
    x = torch.randn(2, 4, 8)
    y = gelu(x)
    assert y.shape == x.shape
    assert not torch.isnan(y).any()


def test_ln_runs():
    ln = LN(8)
    x = torch.randn(2, 4, 8)
    y = ln(x)
    assert y.shape == x.shape


def test_attn_runs(tiny_config):
    attn = Attn(tiny_config)
    x = torch.randn(2, 8, tiny_config.emb_dim)
    y = attn(x)
    assert y.shape == x.shape


def test_ff_runs(tiny_config):
    ff = FF(tiny_config)
    x = torch.randn(2, 8, tiny_config.emb_dim)
    y = ff(x)
    assert y.shape == x.shape


def test_block_runs(tiny_config):
    block = Block(tiny_config)
    x = torch.randn(2, 8, tiny_config.emb_dim)
    y = block(x)
    assert y.shape == x.shape


def test_gpt_forward(tiny_config):
    model = GPT(tiny_config)
    model.eval()
    idx = torch.randint(0, tiny_config.vocab_size, (2, 8))
    with torch.no_grad():
        logits = model(idx)
    assert logits.shape == (2, 8, tiny_config.vocab_size)
    assert not torch.isnan(logits).any()


def test_gpt_rejects_overlong_input(tiny_config):
    model = GPT(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (1, tiny_config.context_length + 1))
    with pytest.raises(ValueError):
        model(idx)


def test_param_count(tiny_config):
    model = GPT(tiny_config)
    n = count_parameters(model)
    assert n > 0
    assert format_num_params(n).endswith(("", "K", "M"))


def test_config_validation():
    with pytest.raises(ValueError):
        GPTConfig(emb_dim=10, n_heads=3)  # 10 % 3 != 0


def test_tokenizer_encode_decode():
    tok = SQLTokenizer.from_tiktoken()
    ids = tok.encode("Hello world")
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    text = tok.decode(ids)
    assert isinstance(text, str)
    assert tok.vocab_size == 50257


def test_tokenizer_validate_against_config():
    tok = SQLTokenizer.from_tiktoken()
    cfg = GPTConfig(vocab_size=50257)
    tok.validate_against_config(cfg.vocab_size)  # should not raise
    with pytest.raises(ValueError):
        tok.validate_against_config(99999)


def test_set_seed_deterministic():
    set_seed(42)
    a = torch.randn(4)
    set_seed(42)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_model_configs_match_yaml():
    for variant in ["10M", "15M", "30M"]:
        with open(f"configs/sqlgpt_{variant.lower()}.yaml") as f:
            cfg = yaml.safe_load(f)["model"]
        model_cfg = GPTConfig(
            vocab_size=cfg["vocab_size"],
            context_length=cfg["context_length"],
            emb_dim=cfg["emb_dim"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            drop_rate=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        model = GPT(model_cfg)
        assert model.config.vocab_size == cfg["vocab_size"]
