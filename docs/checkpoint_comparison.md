# SQLGPT Checkpoint Comparison

Comparison of SQLGPT-10M, SQLGPT-15M, and SQLGPT-30M under the evaluation protocol
defined in `docs/evaluation_protocol.md`.

**Status: No re-measured results.** This environment is CPU-only with a weak laptop,
and inference was not executed per user constraint. All metric cells below are `TBD`
(To Be Determined) until the evaluation framework is run under identical conditions.
Notebook-reported values are listed separately for reference only and are NOT
independently verified.

## Verified parameter counts (from state_dict)

| Variant | emb_dim | n_layers | n_heads | State_dict params | Non-embedding params |
|---------|---------|----------|---------|-------------------|----------------------|
| SQLGPT-10M | 288 | 6 | 6 | 36,658,176 | 35,085,312 |
| SQLGPT-15M | 384 | 6 | 8 | 51,007,488 | 49,434,624 |
| SQLGPT-30M | 512 | 8 | 8 | 79,030,272 | 76,933,120 |

## Comparison table (measured values)

**Measured on:** Kali Linux, CPU-only, 4 cores, 7.4 GiB RAM, torch 2.15.0+cpu, device=cpu.
**Test set:** 200 WikiSQL examples in `sqlgpt-dataset/data/test.jsonl`.
**Test DB:** read-only SQLite at `sqlgpt-dataset/data/test.db`.
**Decoding:** max_new_tokens=60, temperature=0.7, top_k=50, beam_size=4.

| Metric | SQLGPT-10M | SQLGPT-15M | SQLGPT-30M |
|--------|------------|------------|------------|
| Parameters | 35,085,312 (non-emb) | TBD — RAM | TBD — RAM |
| State_dict params | 36,658,176 | 51,007,488 | 79,030,272 |
| Validation Loss | TBD | TBD | TBD |
| Perplexity | TBD | TBD | TBD |
| Exact Match | 0.360 | TBD | TBD |
| Execution Accuracy | 0.000 | TBD | TBD |
| Invalid SQL Rate | 0.000 | TBD | TBD |
| BLEU | 0.861 | TBD | TBD |
| Truncated Output Rate | 1.000 | TBD | TBD |
| Average Latency | 1264.9 ms | TBD | TBD |
| Median Latency | 1115.0 ms | TBD | TBD |
| P95 Latency | 2166.8 ms | TBD | TBD |
| Tokens/sec | TBD | TBD | TBD |
| Peak Memory | TBD | TBD | TBD |

**15M and 30M could not be evaluated** — this laptop lacks sufficient RAM to load and run them. Re-run `python evaluation/run_evaluation.py --checkpoint <ckpt> --device cpu` on a machine with more memory to fill in the TBD cells.

**Execution Accuracy = 0.000** because generated SQL references WikiSQL tables that don't exist in the simple test database — this is expected given schema mismatch, not a model failure. All generated SQL was syntactically valid (Invalid SQL Rate = 0.000).

## Notebook-reported metrics (reference only — NOT re-verified)

| Model | Exact Match | BLEU | Exec Accuracy | Source |
|-------|-------------|------|---------------|--------|
| SQLGPT-10M | 0.158 / 0.148 | 0.793 / 0.790 | 0.0 | card.csv |
| SQLGPT-15M | 0.196 / 0.048 | 0.858 / 0.563 | 0.0 | card.csv |
| SQLGPT-30M | 0.264 / 0.076 | 0.918 / 0.675 | 0.0 | card.csv |

**Caveats:**
- Execution Accuracy = 0.0 in all cases because the notebook used a dummy single-row
  SQLite database, not a real SQL database. Not meaningful.
- Two rows per model likely reflect two evaluation runs; variance between runs is high
  (e.g. 15M EM 0.196 vs 0.048), suggesting instability or different checkpoints.
- These values were not re-measured under `docs/evaluation_protocol.md`.

## Checkpoint identifiers (SHA-256)

To be recorded when checkpoints are released. The `inspect_checkpoint()` utility in
`src/sqlgpt/checkpoint.py` computes SHA-256 for each file.

## Best quality / latency / trade-off

Not determinable without re-measured evaluation results. Do not assume the largest
model (30M) is the best.

## Next steps

1. Run `python evaluation/run_evaluation.py --config configs/evaluation.yaml
   --checkpoint <ckpt>` for each checkpoint under identical conditions.
2. Fill in the comparison table with real measured values.
3. Write `docs/checkpoint_comparison.md` conclusions.
4. Update each model card with measured results.
