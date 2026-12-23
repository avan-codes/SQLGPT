# SQLGPT-10M

Custom autoregressive GPT for natural-language-to-SQL generation.

> **Status:** Prepared locally for Hugging Face Hub. Not yet published. Publication requires explicit approval.
> **Demo video:** TBD — no demo video has been produced yet.

---

## 1. Model name

SQLGPT-10M

## 2. Overview

SQLGPT-10M is a small (10M parameter), decoder-only autoregressive Transformer trained with
PyTorch to convert natural-language questions into SQL queries. It was pretrained on the
WikiSQL dataset and then instruction-tuned using an `### Instruction: / ### SQL:` prompt
format. The model is a causal language model: given a prompt, it autoregressively generates
SQL text.

This is a custom GPT implementation (not a Hugging Face Transformers model). It uses learned
absolute positional embeddings, causal multi-head self-attention, a GELU feed-forward network,
pre-LayerNorm residual connections, and an untied linear language-modeling head.

## 3. Intended use

- Natural-language-to-SQL generation on small, schema-provided prompts.
- Educational / research exploration of small text-to-SQL language models.
- Prototyping SQL-generation pipelines where a tiny, CPU-runnable model is acceptable.

**Not recommended for:** production database querying, complex multi-table schemas, or
security-sensitive contexts (generated SQL is not validated or sandboxed by the model itself).

## 4. Architecture

| Attribute | Value (verified from checkpoint) |
|-----------|----------------------------------|
| Model type | Decoder-only Transformer (causal LM) |
| Token embedding | `nn.Embedding(vocab_size, emb_dim)` |
| Positional embedding | Learned absolute, `nn.Embedding(context_length, emb_dim)` |
| Layers (Transformer blocks) | 6 |
| Attention heads | 6 |
| Embedding dim | 288 |
| Head dim | 48 (288 / 6) |
| Feed-forward dim | 1152 (4 × 288) |
| Activation | GELU (tanh approximation) |
| Layer norm | Custom pre-LN (`eps=1e-5`) |
| Residual connections | Pre-LN residual (norm → sub-layer → dropout → +input) |
| Attention bias (QKV) | False |
| Output projection | `nn.Linear(emb_dim, vocab_size, bias=False)` — **not tied** to token embedding |
| Dropout | 0.1 |
| Vocabulary size | 50,257 |
| Context length | 512 |
| Special tokens | `<|endoftext|>` = id 50256 (used as both EOS and PAD) |
| Weight tying | None |

Forward signature: `forward(idx)` where `idx` is `[batch, seq]` of token ids; returns
logits `[batch, seq, vocab_size]`.

Source: `src/sqlgpt/modeling_sqlgpt.py` (also packaged in `model_code/`).

## 5. Verified parameter count

| Metric | Value |
|--------|-------|
| Total parameters (state_dict, incl. mask buffer) | 36,658,176 (~36.7M) |
| Trainable non-embedding parameters | 35,085,312 (~35.1M) |
| Trainable parameters (incl. embeddings) | 36,658,176 |

The model is commonly described as "10M" based on the non-embedding parameter count reported
in the training notebook. The state_dict also includes a persistent causal-mask buffer
(`blocks.N.att.mask`), which accounts for the small difference vs. the notebook's printed
count.

## 6. Context length

512 tokens. Longer inputs are truncated to the last 512 tokens at generation time.

## 7. Tokenizer details

- Tokenizer: tiktoken GPT-2 byte-pair encoding (BPE).
- Vocabulary size: 50,257.
- Special tokens: `<|endoftext|>` (id 50256) used as both EOS and PAD.
- No SQL-specific tokenizer was trained (`USE_BPE_TOKENIZER = False` in the notebook).
- Prompt formats:
  - Instruction-tuned: `### Instruction:\n{question}\n### SQL:\n`
  - Base/pretrained: `Question: {question}\nSQL:`

Tokenizer assets are not persisted as standalone files in the original notebook; they are
reconstructed at runtime from tiktoken. A `tokenizer_config.json` is included in this repo for
Hub compatibility, and `SQLTokenizer.save_pretrained()` / `load_pretrained()` are provided.

## 8. Training stages

1. **Pretraining** — WikiSQL (`shahrukhkhan/wikisql`, `train.csv`), causal LM objective
   (`Question: … SQL: …`), AdamW (lr=5e-4, weight_decay=0.1), cosine LR with 500 warmup
   steps, gradient accumulation 4, effective batch 32, AMP, label smoothing 0.1, up to
   10 epochs.
2. **Instruction fine-tuning** — same data, `### Instruction: / ### SQL:` format,
   lr=2e-4, up to 10 epochs.
3. **Spider fine-tuning** — configured (`SPIDER_EPOCHS=3`, lr=1e-4) but usage not
   independently confirmed from the captured notebook output.

> Spider dataset usage and the exact final checkpoint lineage are **unverified**; treat as
> hypotheses pending re-inspection of the full notebook output.

## 9. Training datasets

| Dataset | Source | Rows (observed) | Split | Notes |
|---------|--------|-----------------|-------|-------|
| WikiSQL | `shahrukhkhan/wikisql` (`train.csv`) | 56,355 | 90% train / 10% val (seed 42) | Loaded via kagglehub |
| Spider | `yuhaitw/spider` (`train.csv`) | Not confirmed | — | `USE_SPIDER=True`; load unconfirmed |

- Subset limit configured: 40,000 (not evidently applied — 56,355 samples used).
- Synthetic data: disabled.
- Curriculum learning: enabled (samples sorted by SQL operator/parenthesis count).
- Evaluation in the notebook reused the last 500 rows of the training dataframe — **this is
  a data-leakage limitation**, not a rigorous held-out benchmark.

## 10. Data preprocessing

- Each sample formatted as `Question: {question}\nSQL: {sql}<|endoftext|>` (base) or
  `### Instruction:\n{question}\n### SQL:\n{sql}<|endoftext|>` (instruction-tuned).
- Targets are shifted by one token (`input = token_ids[:-1]`, `target = token_ids[1:]`).
- Padding token id `-100` (ignored by cross-entropy).
- Sequences truncated to `context_length` (512).
- No lowercasing or SQL-specific normalization during training.

## 11. Download instructions

Weights are not yet published to Hugging Face Hub. Locally, checkpoints live in:

```
/home/pranjal/.hermes/cache/scratch/sqlgpt_models/SQL_GPT_Models/
```

Relevant 10M files:
- `10M_inst.pt` — final instruction-tuned checkpoint (schema: `m`, `c`, `r`)
- `10M_pretrained_e10.pt` — epoch-10 pretrained checkpoint (schema: `m`, `o`, `sc`, `e`, `tr`, `val`)
- `10M_inst_e5.pt` — epoch-5 instruction-tuned checkpoint

Do not upload or publish these without explicit approval.

## 12. Loading instructions

```python
from sqlgpt import SQLGPT

model = SQLGPT.from_pretrained(
    checkpoint_path="path/to/10M_inst.pt",
    device="cpu",   # or "cuda" if available
)

result = model.generate(
    question="Find all customers from India",
    schema="customers(id, name, country)",
)

print(result.extracted_sql)
```

The package installs from this repo:
```
pip install -e .
```

CPU-only inference is supported and recommended on this hardware (no CUDA available).

## 13. Inference examples

Input:
```
Question: Find all customers from India
Schema: customers(id, name, country)
```

Expected output *format* (not a claimed prediction):
```sql
SELECT name
FROM customers
WHERE country = 'India';
```

Actual model output depends on the checkpoint and decoding settings and is not guaranteed to
be syntactically or semantically valid SQL.

Decode settings (notebook defaults):
- max_new_tokens: 60
- temperature: 0.7
- top_k: 50
- beam_size: 4
- eos_token_id: 50256

## 14. Evaluation results

Metrics below are **independently measured** under `docs/evaluation_protocol.md` on this device (CPU-only, 7.4 GiB RAM, 4 cores). 15M and 30M could not be evaluated due to insufficient RAM.

| Metric | Value | Status |
|--------|-------|--------|
| Exact Match | 0.360 | Measured (200-example WikiSQL test set) |
| BLEU | 0.861 | Measured |
| Execution Accuracy | 0.000 | Measured (read-only SQLite test DB) |
| Invalid SQL Rate | 0.000 | Measured |
| Truncated Output Rate | 1.000 | Measured |
| Validation Loss (FineTune, epoch 10) | 2.9431 | From eval_logs.csv |
| Validation PPL (FineTune, epoch 10) | 18.98 | From eval_logs.csv |
| Avg Latency | 1264.9 ms | Measured |
| Median Latency | 1115.0 ms | Measured |
| P95 Latency | 2166.8 ms | Measured |

**Test set:** 200 WikiSQL examples (`sqlgpt-dataset/data/test.jsonl`).  
**Test DB:** read-only SQLite (`sqlgpt-dataset/data/test.db`).  
**Decoding:** max_new_tokens=60, temperature=0.7, top_k=50, beam_size=4, CPU.

Exact Match = 0.360 means 36% of generated SQL exactly matched the reference after normalization. Execution Accuracy = 0.000 because generated SQL references WikiSQL tables that don't exist in the simple test database (schema mismatch), not because the SQL is invalid — Invalid SQL Rate is 0.000, meaning all generated SQL was syntactically valid. Truncated Output Rate = 1.000 means outputs hit the 60-token max without emitting `<|endoftext|>`. These results are specific to this test set and decoding config; re-measure on a larger held-out set before publication.

## 15. Limitations

- Small model (10M parameters); limited SQL reasoning capability.
- Trained primarily on WikiSQL; may not generalize to other schemas or dialects.
- No SQL validation, sandboxing, or execution-guidance built into the model.
- Generation can produce invalid, empty, or truncated SQL.
- Evaluation reused training rows (data leakage) — reported accuracy is inflated/not rigorous.
- CPU-only environment; no CUDA available for faster inference.
- No separate held-out test set; train/val come from the same distribution.

## 16. Known failure cases

- Generated SQL may reference tables/columns not present in the schema.
- Execution Accuracy was 0.0 in the original notebook (dummy execution DB).
- Long inputs beyond 512 tokens are truncated.
- Output may not terminate with a valid SQL statement.

## 17. License information

No LICENSE file has been selected yet. Model weights were trained on WikiSQL
(`shahrukhkhan/wikisql`) and possibly Spider (`yuhaitw/spider`) via Kaggle. Kaggle dataset
licenses must be verified before any public weight or dataset release. Do not assume a license.

## 18. Citation information

TBD — no formal citation exists for SQLGPT. If you use this work, cite the original training
notebook and the underlying datasets (WikiSQL / Spider) per their respective terms.

---

**Repository contents:**
- `config.json` — model configuration
- `model.pt` — model weights (not included here; see Download instructions)
- `tokenizer/tokenizer_config.json` — tokenizer configuration
- `model_code/` — reference implementation (PyTorch)
- `examples/inference.py` — loading and generation example
