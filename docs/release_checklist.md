# SQLGPT Release Checklist

Before any public release (model weights, dataset, Space), every item below must
be checked. A release is NOT complete if a critical check has failed.

## 1. Secrets & credentials
- [ ] No API tokens, HF access tokens, or passwords in any committed file.
- [ ] `.gitignore` excludes `.env`, `*.key`, `*.pem`, `secret*`, `credentials*`.
- [ ] `git status` shows no tracked secrets.

## 2. Repository contents
- [ ] `src/sqlgpt/` contains `modeling_sqlgpt.py`, `tokenizer.py`, `checkpoint.py`,
      `generation.py`, `inference.py`, `utils.py`, `__init__.py`.
- [ ] `configs/` contains `sqlgpt_10m.yaml`, `sqlgpt_15m.yaml`, `sqlgpt_30m.yaml`,
      `evaluation.yaml`.
- [ ] `pyproject.toml`, `requirements.txt`, `.gitignore` present.
- [ ] `tests/` contains test files; `pytest` passes on lightweight tests.
- [ ] `evaluation/` contains `run_evaluation.py`, `sql_executor.py`, `metrics/`,
      `error_analysis.py`.
- [ ] `docs/` contains `project_audit.md`, `architecture.md`, `training_pipeline.md`,
      `evaluation_protocol.md`, `checkpoint_comparison.md`, `limitations.md`,
      `release_checklist.md`, `agent_progress.md`.
- [ ] `notebooks/` contains the original notebook (preserved, unmodified).
- [ ] Large weights (`*.pt`) are NOT in git; they live outside the repo.

## 3. Checkpoint integrity
- [ ] All 10 checkpoints inspected: schemas, keys, state_dict param counts verified.
- [ ] 10M checkpoint loads and runs a forward pass on CPU (verified by test).
- [ ] 15M / 30M checkpoints inspected (metadata only; load test deferred by RAM).
- [ ] SHA-256 recorded for each checkpoint to be released.

## 4. Dataset provenance
- [ ] WikiSQL source: `shahrukhkhan/wikisql` (56,355 rows) confirmed.
- [ ] Spider source: `yuhaitw/spider` — usage NOT confirmed (unverified).
- [ ] `scripts/prepare_dataset.py` produces train/validation/test splits.
- [ ] No dataset records redistributed until Kaggle licenses verified.
- [ ] Manifest records source, split seed, dedup, and subset limit.

## 5. Licensing
- [ ] No LICENSE selected yet — do NOT publish a license without verification.
- [ ] Kaggle dataset licenses (WikiSQL, Spider) must be reviewed.
- [ ] tiktoken GPT-2 tokenizer license confirmed compatible.

## 6. Evaluation
- [ ] `docs/evaluation_protocol.md` defines identical conditions across checkpoints.
- [ ] `evaluation/run_evaluation.py` is the single evaluation entry point.
- [ ] Metrics NOT yet measured — mark `TBD` in model cards until measured.
- [ ] No fabricated or notebook-reported metrics presented as independently verified.

## 7. Hugging Face assets (local only)
- [ ] `sqlgpt-10m/`, `sqlgpt-15m/`, `sqlgpt-30m/` prepared locally.
- [ ] Each contains `config.json`, `tokenizer/tokenizer_config.json`, `README.md`,
      `model_code/`, `examples/inference.py`.
- [ ] `model.pt` NOT copied into repo (weights stay outside git).
- [ ] Model cards mark unmeasured metrics as `TBD`.
- [ ] NOT published to Hugging Face Hub (requires explicit approval).

## 8. Hugging Face Space
- [ ] `sqlgpt-playground/` prepared locally (Gradio app).
- [ ] CPU-only; 10M checkpoint only; no user-supplied DB credentials.
- [ ] NOT deployed (requires explicit approval).

## 9. Documentation
- [ ] Root `README.md` with overview, install, inference, evaluation, HF links.
- [ ] `docs/project_audit.md` complete.
- [ ] `docs/agent_progress.md` current (not pushed to GitHub).

## 10. Tests
- [ ] `tests/test_model.py` — model architecture, tokenizer, parameter count.
- [ ] `tests/test_checkpoint.py` — checkpoint inspect/load.
- [ ] `tests/test_generation.py` — greedy, sampling, top-p, beam search.
- [ ] `tests/test_metrics.py` — SQL extraction.
- [ ] `tests/test_inference.py` — SQLGPT interface.
- [ ] 26 lightweight tests pass. Checkpoint load test passes for 10M.

## 11. Release gate
- [ ] No public announcement with unsupported performance claims.
- [ ] Explicit user approval obtained before publishing anything.
- [ ] `docs/final_report.md` written summarizing what was done and what remains.

Approver: ____________________  Date: __________
