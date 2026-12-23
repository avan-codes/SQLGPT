# SQLGPT Limitations

- **Small model scale.** All variants (10M / 15M / 30M parameters) are small
  autoregressive Transformers; SQL reasoning is limited compared to larger LLMs.
- **Single dataset.** Trained primarily on WikiSQL (`shahrukhkhan/wikisql`).
  Generalization to other schemas, dialects (PostgreSQL, MySQL), or complex
  multi-table queries is untested and likely poor.
- **No SQL validation.** The model does not validate, sandbox, or execute the SQL
  it generates. Output may be invalid, empty, or truncated.
- **Data leakage in reported metrics.** The notebook's evaluation reused the last
  500 rows of the training dataframe; train/val share the same distribution.
  Reported Exact Match / BLEU / Execution Accuracy are not rigorous benchmarks.
- **Dummy execution database.** Original execution accuracy was 0.0 because the
  execution DB was a single-row dummy table, not a real SQL database.
- **Spider usage unconfirmed.** Spider fine-tuning was configured but its
  execution and impact are not independently verified from captured output.
- **CPU-only.** No CUDA available in this environment; inference is slow and the
  30M checkpoint may not load comfortably alongside the OS on low-RAM machines.
- **No tokenizer assets persisted.** The tokenizer is reconstructed at runtime
  from tiktoken GPT-2; no standalone `vocab.json`/`merges.txt` exists in the
  original notebook.
- **No separate held-out test set.** A rigorous held-out test set must be
  created before publishing comparative results.
- **License unverified.** No LICENSE selected; Kaggle dataset licenses must be
  checked before public release.

## Performance claims

No state-of-the-art claim is made. No performance claim (latency, accuracy,
throughput) has been independently measured in this environment. All notebook-
reported metrics are marked as such and must be re-measured under
`docs/evaluation_protocol.md` before publication.
