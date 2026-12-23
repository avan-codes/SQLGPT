# SQLGPT Evaluation Protocol

Frozen evaluation protocol for comparing SQLGPT-10M, SQLGPT-15M, and SQLGPT-30M
under identical conditions. This protocol has been defined but the metrics have
NOT been re-measured in this environment (CPU-only, weak laptop; no inference
executed per user constraint).

## Held-out test set

- A separate held-out test set MUST be used for every checkpoint — not rows from
  the training dataframe.
- The test set, its version, and its split seed are recorded alongside results.
- Train/validation/test splits are kept separate (see `scripts/prepare_dataset.py`).

## Identical conditions (applied to every checkpoint)

| Setting | Value |
|---------|-------|
| Test examples | Same set for all checkpoints |
| Prompt construction | `### Instruction:\n{q}\nSchema: {s}\n### SQL:\n` |
| Schema representation | Schema string appended to instruction |
| Decoding | max_new_tokens=60, temperature=0.7, top_k=50, beam_size=4 |
| SQL normalization | collapse whitespace; strip trailing `;`; NO lowercasing |
| Database instances | Isolated read-only SQLite test DBs |
| Device | CPU |
| Batch size | 1 |

## Required metrics

Language-model:
- Validation cross-entropy loss
- Perplexity (consistent tokenization and loss-masking: padding id `-100` ignored)

SQL-generation:
- Exact Match Accuracy
- Execution Accuracy
- Test-Suite Execution Accuracy (when a real test DB is available)
- Invalid SQL Rate
- Empty Output Rate
- Truncated Output Rate
- Timeout Rate

Performance:
- Average, median, P95 inference latency
- Tokens per second
- Peak memory
- Hardware, device, batch size, decoding config reported alongside

## SQL normalization

Only semantics-preserving transformations:
- Strip leading/trailing whitespace
- Collapse internal whitespace
- Strip a single trailing semicolon

Lowercasing is NOT applied by default because it changes string values and
identifiers. The exact normalization applied is documented per result.

## SQL execution safeguards

- Read-only SQLite (`mode=ro`, `PRAGMA query_only = ON`)
- Only SELECT / WITH / EXPLAIN permitted
- Destructive keywords blocked (DROP, DELETE, INSERT, UPDATE, ALTER, CREATE,
  TRUNCATE, PRAGMA, ATTACH, etc.)
- Query timeout and row limits
- Fresh connection per query; database not modified
- No network, no filesystem access, no production database connections
- No user-supplied database credentials

## Error analysis categories

SELECT, FROM, WHERE, JOIN, GROUP BY, HAVING, Aggregation, ORDER BY, LIMIT,
Subqueries, Schema linking, Generalization, Execution error.

Representative failure cases saved with: input question, schema, reference SQL,
predicted SQL, normalized prediction, execution result, error category.

## Reporting

Per checkpoint, record:
- Checkpoint identifier or cryptographic hash (SHA-256)
- Dataset version and revision
- Evaluation-code version
- Model configuration
- Inference settings
- All metrics above

Results are written to `evaluation/results/results.json`,
`evaluation/results/comparison.csv`, and `evaluation/results/failure_cases.json`.
