# SQLGPT

Natural-language-to-SQL generation with small, custom autoregressive GPT models
(10M / 15M / 30M parameters), built in PyTorch and prepared for Hugging Face Hub.

> **Status:** Refactored into a reusable Python project with tests, an evaluation
> framework, model cards, and a Gradio Space — all prepared **locally**. Nothing has
> been published to Hugging Face Hub. Publication requires explicit approval.

---

## Project structure

- `backend/` — FastAPI/Gradio backend serving SQL generation (`app.py`, `requirements.txt`)
- `frontend/` — HTML/CSS/JS frontend (`index.html`, `style.css`, `app.js`)
- `metrics/` — evaluation result CSVs and metric plots
- `notebooks/` — training notebooks (e.g. `SQLGPT_from_scratch_Completed.ipynb`)
- `evaluation/` — evaluation protocol, metrics, and error analysis
- `scripts/` — dataset preparation
- `sqlgpt-playground/` — Gradio demo app
- `SQL_GPT_Models/` — model checkpoints (large, git-ignored, released via Hugging Face)
- `trash/` — local scratch, never committed

The older `docs/`, `backends/`, `sqlgpt-*/`, `src/sqlgpt/`, `tests/`, and `configs/` directories have been removed from this layout.

## Project overview

SQLGPT converts natural-language questions into SQL queries. It was pretrained on
WikiSQL and instruction-tuned with an `### Instruction: / ### SQL:` prompt format.
Three checkpoints exist (10M, 15M, 30M parameters), all using tiktoken's GPT-2
vocabulary (50,257 tokens) and a 512-token context.

## Model variants

| Variant | emb_dim | n_layers | n_heads | State_dict params | Non-embedding params |
|---------|---------|----------|---------|-------------------|----------------------|
| SQLGPT-10M | 288 | 6 | 6 | 36,658,176 | 35,085,312 |
| SQLGPT-15M | 384 | 6 | 8 | 51,007,488 | 49,434,624 |
| SQLGPT-30M | 512 | 8 | 8 | 79,030,272 | 76,933,120 |

Parameter counts verified by instantiating the model and summing checkpoint tensors.

## Capabilities

- Load any SQLGPT checkpoint outside Jupyter (CPU or CUDA).
- Generate SQL from a question + optional schema.
- Greedy, temperature, top-k, top-p sampling, and beam search.
- Evaluate checkpoints under a shared protocol (`evaluation/run_evaluation.py`).
- Prepare dataset splits (`scripts/prepare_dataset.py`).
- Run a Gradio demo (`sqlgpt-playground/`).

## Architecture

Custom decoder-only GPT: learned absolute positional embeddings, causal MHA,
GELU FFN, pre-LayerNorm residual connections, untied LM head. See
`docs/architecture.md`.

## Training pipeline

Pretraining on WikiSQL → instruction fine-tuning → optional Spider fine-tuning.
See `docs/training_pipeline.md`. Not re-executed in this environment.

## Dataset

WikiSQL (`shahrukhkhan/wikisql`, 56,355 rows) confirmed; Spider unconfirmed.
Records not redistributed pending license verification. See
`docs/dataset_card_notes.md` and `scripts/prepare_dataset.py`.

## Evaluation

Shared protocol across checkpoints: Exact Match, Execution Accuracy, BLEU,
Invalid SQL Rate, latency, memory. See `docs/evaluation_protocol.md`.

**10M measured results (CPU-only, 200-example WikiSQL test set, read-only SQLite DB):**
- Exact Match: 0.360 | BLEU: 0.861 | Execution Accuracy: 0.000
- Invalid SQL Rate: 0.000 | Truncated Output Rate: 1.000
- Avg/Median/P95 Latency: 1264.9 / 1115.0 / 2166.8 ms

Execution Accuracy = 0.000 because generated SQL references WikiSQL tables not present
in the test database (schema mismatch), not because the SQL is invalid — all generated
SQL was syntactically valid (Invalid SQL Rate = 0.000).

15M and 30M could not be evaluated on this device (insufficient RAM). Metrics
for those variants are TBD until measured on a machine with more memory. See
`evaluation/results/results.json` and `evaluation/results/comparison.csv`.

## Installation

```bash
git clone <repo>
cd SQLGPT
pip install -e .
```

Requires: `torch>=2.0.0`, `tiktoken>=0.5.0`, `PyYAML>=6.0`.

## Inference

```python
from sqlgpt import SQLGPT

model = SQLGPT.from_pretrained(
    checkpoint_path="path/to/10M_inst.pt",
    device="cpu",
)

result = model.generate(
    question="Find all customers from India",
    schema="customers(id, name, country)",
)

print(result.extracted_sql)
```

## Evaluation

```bash
python evaluation/run_evaluation.py \
    --config configs/evaluation.yaml \
    --checkpoint path/to/10M_inst.pt \
    --device cpu
```

## Hugging Face

Model repos prepared locally: `sqlgpt-10m`, `sqlgpt-15m`, `sqlgpt-30m`.
Dataset prep: `sqlgpt-dataset/`.
Space: `sqlgpt-playground/`.

**Not published.** Requires explicit approval before any public upload.

## Demo

Gradio Space at `sqlgpt-playground/` (CPU-only, 10M checkpoint). Not deployed.

## Limitations

See `docs/limitations.md`. Key items: small models, WikiSQL-only, no SQL
validation, data leakage in reported metrics, CPU-only, no held-out test set.

## License

No LICENSE selected. Model trained on WikiSQL/Spider via Kaggle — licenses must be
verified before release.

## Citation

TBD.

## Contribution

See `docs/release_checklist.md` for the release gate. Do not commit secrets or
large weights.
