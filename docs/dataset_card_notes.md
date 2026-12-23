# SQLGPT Dataset Card Notes

These notes support the Hugging Face dataset card (`sqlgpt-dataset/README.md`).
No dataset records are included here; redistribution is withheld pending license
verification.

## Dataset description

SQLGPT was trained on WikiSQL (`shahrukhkhan/wikisql`, `train.csv`) and
configured to also use Spider (`yuhaitw/spider`). The dataset converts
natural-language questions into SQL queries.

## Data sources

| Dataset | Source | Rows observed | License status |
|---------|--------|---------------|----------------|
| WikiSQL | `shahrukhkhan/wikisql` (`train.csv`) | 56,355 | Unverified — check Kaggle |
| Spider | `yuhaitw/spider` (`train.csv`) | Not confirmed | Unverified — check Kaggle |

## Fields (standardized schema)

| Field | Description |
|-------|-------------|
| id | Stable identifier (sha256 of question+sql+index) |
| question | Natural-language question |
| schema | Database schema string (may be empty if not provided) |
| reference_sql | Gold SQL query |
| db_id | Database identifier |
| difficulty | easy / medium / hard (heuristic) |
| source | Original dataset source |

## Splits

Train / validation / test are produced by `scripts/prepare_dataset.py`
(90/10 train/val with seed 42, then a held-out slice for test). Exact counts are
recorded in `sqlgpt-dataset/data/manifest.json`.

## Preprocessing

- Samples formatted as `Question: {q}\nSQL: {s}<|endoftext|>` (base) or
  `### Instruction:\n{q}\n### SQL:\n{s}<|endoftext|>` (instruction-tuned).
- Exact (question, sql) duplicates removed.
- Optional subset limit (40,000) and curriculum sorting by SQL complexity.
- Sequences truncated to context_length (512).

## Licensing

**Not verified.** Do not redistribute records until the Kaggle dataset licenses
are reviewed. Until then, publish only:
- dataset-preparation scripts (`scripts/prepare_dataset.py`)
- documented download instructions
- preprocessing configurations
- an explanation of the licensing limitation

## Intended use

Training and evaluating text-to-SQL language models (SQLGPT family).

## Limitations

- Single-domain (WikiSQL); generalization to other schemas untested.
- Train/val split in the original notebook reused the training distribution;
  a rigorous held-out test set is recommended.
- Spider usage unconfirmed.

## Known biases

- Reflects biases present in WikiSQL / Spider source data.
- SQL dialect limited to what the source datasets contain.

## Data leakage considerations

The original notebook's evaluation reused the last 500 training rows. This is a
leakage limitation; reported accuracy is not a rigorous benchmark.

## Citation

TBD — cite WikiSQL and Spider per their respective terms.
