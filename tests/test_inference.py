"""Unit tests for the inference interface."""

import torch

from sqlgpt.inference import SQLGPT, extract_sql
from sqlgpt.modeling_sqlgpt import GPT, GPTConfig
from sqlgpt.tokenizer import SQLTokenizer


def test_sqlgpt_constructs_from_model_and_tok():
    config = GPTConfig(
        vocab_size=50257, context_length=16, emb_dim=16,
        n_heads=4, n_layers=1, drop_rate=0.0,
    )
    model = GPT(config)
    tok = SQLTokenizer.from_tiktoken()
    wrapper = SQLGPT(model=model, tokenizer=tok, config=config, device="cpu")
    assert wrapper.num_params > 0


def test_extract_sql_variants():
    assert extract_sql("### SQL:\nSELECT 1<|endoftext|>") == "SELECT 1"
    assert extract_sql("SQL:SELECT 1") == "SELECT 1"
    assert extract_sql("plain sql") == "plain sql"


def test_forward_passthrough():
    config = GPTConfig(
        vocab_size=50257, context_length=16, emb_dim=16,
        n_heads=4, n_layers=1, drop_rate=0.0,
    )
    model = GPT(config)
    tok = SQLTokenizer.from_tiktoken()
    wrapper = SQLGPT(model=model, tokenizer=tok, config=config, device="cpu")
    idx = torch.randint(0, config.vocab_size, (1, 4))
    logits = wrapper.forward(idx)
    assert logits.shape == (1, 4, config.vocab_size)
