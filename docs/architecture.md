# SQLGPT Architecture

SQLGPT is a custom autoregressive (decoder-only) Transformer implemented in PyTorch
for natural-language-to-SQL generation. The architecture is preserved exactly from the
original training notebook; no modifications were made for Hugging Face compatibility.

## Model family

| Variant | emb_dim | n_layers | n_heads | head_dim | ffn_dim | Non-embedding params | State_dict params (incl. mask) |
|---------|---------|----------|---------|----------|---------|----------------------|--------------------------------|
| SQLGPT-10M | 288 | 6 | 6 | 48 | 1152 | 35,085,312 | 36,658,176 |
| SQLGPT-15M | 384 | 6 | 8 | 48 | 1536 | 49,434,624 | 51,007,488 |
| SQLGPT-30M | 512 | 8 | 8 | 64 | 2048 | 76,933,120 | 79,030,272 |

Parameter counts are verified by instantiating the model and by summing the
checkpoint state_dict tensors. The difference between "non-embedding" and
"state_dict" counts comes from (a) the token+position embedding tables and
(b) the persistent causal-mask buffer `blocks.N.att.mask` registered in each
attention block.

## Component descriptions

### Token + Positional Embedding
- `tok = nn.Embedding(vocab_size, emb_dim)` — learned token embeddings.
- `pos = nn.Embedding(context_length, emb_dim)` — learned **absolute** positional
  embeddings (not sinusoidal).
- Input: `x = tok(idx) + pos(arange(t))`, followed by dropout.
- Vocabulary: 50,257 (tiktoken GPT-2).
- Context length: 512.

### Transformer Block (pre-LN residual)
Each block applies:
```
x = x + Dropout(Attn(LN(x)))
x = x + Dropout(FFN(LN(x)))
```
i.e. layer normalization happens **before** each sub-layer, with a residual
connection around it.

### Multi-Head Self-Attention (causal)
- Separate projections `wq`, `wk`, `wv`, `out` (all `Linear(emb_dim, emb_dim)`).
- `qkv_bias = False`.
- Scaled dot-product: `softmax((Q K^T) / sqrt(head_dim))` with an upper-triangular
  causal mask (registered buffer) applied to future positions.
- Dropout applied to attention weights.

### Feed-Forward Network
`Linear(emb_dim, 4*emb_dim) -> GELU(tanh approximation) -> Linear(4*emb_dim, emb_dim)`

### Layer Normalization
Custom `LN` module with learnable scale `s` (init 1) and bias `b` (init 0),
`eps=1e-5`, mean/variance over the last dimension with `unbiased=False`.

### Language-Modeling Head
`nn.Linear(emb_dim, vocab_size, bias=False)` — **not tied** to the token
embedding matrix.

### Forward pass
```
forward(idx: LongTensor [batch, seq]) -> FloatTensor [batch, seq, vocab_size]
```
Inputs longer than `context_length` raise a ValueError (caller must truncate).

## What was NOT changed
- No weight tying added.
- No FlashAttention / memory-efficient attention substituted.
- No different normalization (RMSNorm) substituted.
- No rotary positional embeddings substituted.
- No GQA/MQA substituted (standard MHA preserved).

Source: `src/sqlgpt/modeling_sqlgpt.py`; also packaged in each HF model repo under
`model_code/`.
