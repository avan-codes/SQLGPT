"""Unit tests for generation."""

import pytest
import torch

from sqlgpt.generation import GenerationConfig, generate
from sqlgpt.modeling_sqlgpt import GPT, GPTConfig
from sqlgpt.tokenizer import SQLTokenizer


@pytest.fixture
def tiny_model_and_tok():
    config = GPTConfig(
        vocab_size=50257,
        context_length=16,
        emb_dim=16,
        n_heads=4,
        n_layers=1,
        drop_rate=0.0,
        qkv_bias=False,
    )
    model = GPT(config)
    model.eval()
    tok = SQLTokenizer.from_tiktoken()
    return model, tok


def test_generate_greedy(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    cfg = GenerationConfig(max_new_tokens=5, temperature=0.0, top_k=0, do_sample=False, beam_size=1)
    out = generate(model, tok, "Question: hi\nSQL:", config=cfg, device="cpu")
    assert isinstance(out.text, str)
    assert out.num_new_tokens == 5


def test_generate_sampling(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    cfg = GenerationConfig(max_new_tokens=5, temperature=0.7, top_k=50, do_sample=True, beam_size=1)
    out = generate(model, tok, "Question: hi\nSQL:", config=cfg, device="cpu")
    assert isinstance(out.text, str)


def test_generate_top_p(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    cfg = GenerationConfig(max_new_tokens=5, temperature=0.7, top_p=0.9, do_sample=True, beam_size=1)
    out = generate(model, tok, "Question: hi\nSQL:", config=cfg, device="cpu")
    assert isinstance(out.text, str)


def test_generate_beam_search(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    cfg = GenerationConfig(max_new_tokens=5, temperature=0.7, top_k=50, beam_size=2, do_sample=False)
    out = generate(model, tok, "Question: hi\nSQL:", config=cfg, device="cpu")
    assert isinstance(out.text, str)


def test_generate_eos_stops(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    cfg = GenerationConfig(max_new_tokens=50, temperature=0.7, top_k=50, eos_token_id=tok.eos, beam_size=1)
    out = generate(model, tok, "Question: hi\nSQL:", config=cfg, device="cpu")
    # Should not exceed max_new_tokens.
    assert out.num_new_tokens <= 50


def test_generate_context_truncation(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    # Prompt longer than context_length — generation truncates to last context_length tokens.
    long_prompt = "Question: " + " ".join(["word"] * 100) + "\nSQL:"
    cfg = GenerationConfig(max_new_tokens=3, top_k=10, beam_size=1)
    out = generate(model, tok, long_prompt, config=cfg, device="cpu")
    assert isinstance(out.text, str)
