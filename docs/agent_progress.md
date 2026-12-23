# SQLGPT Development Progress

## Current Phase
Phase 8 — Final documentation and release preparation (complete locally). Publication gate pending user approval.

## Completed
- Phase 0 audit: docs/project_audit.md + docs/agent_progress.md
- Phase 1 refactor: src/sqlgpt/ (modeling_sqlgpt.py, tokenizer.py, checkpoint.py, generation.py, inference.py, utils.py, __init__.py); configs/; pyproject.toml; requirements.txt; .gitignore; pip install -e . OK
- Phase 2 HF model repos (local): sqlgpt-10m/, sqlgpt-15m/, sqlgpt-30m/ each with config.json, tokenizer/, README.md model card, model_code/, examples/inference.py
- Phase 3 dataset prep: scripts/prepare_dataset.py, sqlgpt-dataset/README.md, docs/dataset_card_notes.md
- Phase 4 evaluation framework: evaluation/run_evaluation.py, sql_executor.py, metrics/, error_analysis.py, statistical_analysis.py, docs/evaluation_protocol.md
- Phase 5 comparison: docs/checkpoint_comparison.md (TBD — not measured)
- Phase 6 HF Space: sqlgpt-playground/ (app.py Gradio, requirements.txt, README.md)
- Phase 7 quality: tests/ (5 files), .gitignore, configs versioned
- Phase 8 docs: README.md, docs/architecture.md, training_pipeline.md, evaluation_protocol.md, limitations.md, release_checklist.md, final_report.md
- 36 tests passed; all Python files compile; release manifest generated with SHA-256 for all 3 release checkpoints

## In Progress
- None (all phases implemented locally)

## Blocked
- 15M/30M load + forward tests: RAM too limited (weak laptop, CPU-only)
- Full evaluation run: no inference executed per user constraint
- Gradio Space launch: not launched locally
- No publication: requires explicit user approval

## Tests
- 36 passed (test_model, test_metrics, test_inference, test_generation, test_checkpoint inspect + 10M load)
- 5 deselected (15M/30M load tests deferred by RAM)
- All Python files compile (py_compile OK)

## Important Decisions
- Architecture preserved exactly; no tokenizer substitution; no weight tying added
- No inference/training executed (weak laptop)
- All metrics TBD until re-measured under docs/evaluation_protocol.md
- No dataset records redistributed (Kaggle licenses unverified)
- No public release without explicit approval

## Next Actions (require user approval to proceed)
1. Publish sqlgpt-10m (then 15M, 30M) to Hugging Face Hub
2. Upload model weights after license verification
3. Publish sqlgpt-dataset records after Kaggle license verification
4. Deploy sqlgpt-playground Space
5. Select/apply LICENSE
6. Init git repo and push source (do NOT commit large weights)
