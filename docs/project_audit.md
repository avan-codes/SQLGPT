# SQLGPT Project Audit

**Audit date:** 2026-11-30 (session start)
**Auditor:** Hermes Agent (Senior AI/ML Engineer role)
**Project root:** `/home/pranjal/Desktop/Projects/Github/LLM_Projects/SQLGPT`
**Constraint:** No model inference or training executed (weak laptop — CPU-only, 7.4 GiB RAM, 4 cores, no CUDA). All findings are from static inspection of the notebook and checkpoint files only.

---

## 1. Project Inventory

| Item | Path / Location | Status |
|------|-----------------|--------|
| Root directory | `/home/pranjal/Desktop/Projects/Github/LLM_Projects/SQLGPT` | Present (no git repo initialized) |
| Training notebook | `SQLGPT_from_scratch_Completed.ipynb` (1012 lines, 20 cells) | Present — the single source of architecture, tokenizer, training, generation, and evaluation logic |
| Prompt/spec doc | `prompt.md` (33 KB) | Present — task specification |
| Model weight archives | `SQL_GPT_Models-20261130T144206Z-1-00{1,2,3}.zip` | Present (3 zips, ~2.6 GB combined) |
| Extracted checkpoints | `/home/pranjal/.hermes/cache/scratch/sqlgpt_models/SQL_GPT_Models/` | Extracted for inspection (10 `.pt` files + metadata CSVs/PNGs) |
| Python source (`.py`) | None | Absent — everything lives in the notebook |
| Config files (`.yaml`/`.json`) | None | Absent |
| Dataset files (`.csv`/`.jsonl`/`.db`) | None in project root | Absent — datasets loaded at runtime via kagglehub / Hugging Face |
| Git repository | None | `git status` returned exit 128 (not a repo) |

## 2. Checkpoint Inventory

All checkpoints use PyTorch `.pt` pickle format. Two checkpoint schemas exist:

**Final-checkpoint schema** (keys `m`, `c`, `r`):
- `m`: model `state_dict`
- `c`: model configuration dict
- `r`: training-results metadata dict

**Epoch-checkpoint schema** (keys `m`, `o`, `sc`, `e`, `tr`, `val`):
- `m`: model `state_dict`
- `o`: optimizer state_dict
- `sc`: scheduler state_dict
- `e`: epoch number
- `tr`: train loss
- `val`: validation loss

| Checkpoint | Size | Schema | Config (`c`) present? | Source zip |
|------------|------|--------|----------------------|------------|
| `10M_inst.pt` | 427 MB | final (`m`,`c`,`r`) | yes | 002 |
| `10M_inst_e5.pt` | 147 MB | epoch (`m`,`o`,`sc`,`e`,`tr`,`val`) | no | 002 |
| `10M_pretrained_e10.pt` | 427 MB | epoch | no | 001 |
| `15M_inst.pt` | 204 MB | final | yes | 002 |
| `15M_inst_e5.pt` | 600 MB | epoch | no | 003 |
| `15M_pretrained_e10.pt` | 600 MB | epoch | no | 002 |
| `30M_inst.pt` | 316 MB | final | yes | 002 |
| `30M_inst_e5.pt` | 932 MB | epoch | no | 003 |
| `30M_pretrained_e5.pt` | 932 MB | epoch | no | 001 |

**Verified parameter counts from state_dict tensors (not assumed):**

| Variant | emb_dim | n_layers | n_heads | state_dict param count | Notebook-reported count |
|---------|---------|----------|---------|------------------------|-------------------------|
| 10M | 288 | 6 | 6 | 36,658,176 | 35,085,312 |
| 15M | 384 | 6 | 8 | 51,007,488 | 49,434,624 |
| 30M | 512 | 8 | 8 | 79,030,272 | 76,933,120 |

**Note:** The state_dict counts (36.6M / 51.0M / 79.0M) differ from the notebook's `sum(p.numel())` prints (35.1M / 49.4M / 76.9M). The notebook counts only `model.parameters()`; the state_dict also includes the persistent causal-mask buffer `blocks.N.att.mask` (a registered `register_buffer`), which accounts for the difference. This is verified fact, not an assumption.

All state_dicts share the same 89-key (10M/15M) / 117-key (30M) structure:
`tok.weight`, `pos.weight`, `blocks.{i}.att.{mask,wq,wk,wv,out}`, `blocks.{i}.ff.net.{0,2}`, `blocks.{i}.{n1,n2}`, `fn.*`, `head.*`

## 3. Architecture Specifications (verified from notebook source)

- **Type:** Decoder-only autoregressive Transformer (causal LM)
- **Token embedding:** `nn.Embedding(vocab_size, emb_dim)` → `tok.weight`
- **Positional embedding:** learned `nn.Embedding(context_length, emb_dim)` → `pos.weight` (absolute, not sinusoidal)
- **Dropout:** applied after emb+pos sum and after each sub-layer (`drop_rate=0.1`)
- **Transformer block:** Pre-LN residual — `LN -> Attn -> Dropout -> +residual` then `LN -> FFN -> Dropout -> +residual`
- **Attention:** causal multi-head self-attention, separate `wq`/`wk`/`wv`/`out` projections, `qkv_bias=False`, head dim = `emb_dim / n_heads`, scaled dot-product `sqrt(hd)`, upper-triangular causal mask registered as buffer
- **FFN:** `Linear(emb_dim, 4*emb_dim) -> GELU (tanh approximation) -> Linear(4*emb_dim, emb_dim)`
- **LayerNorm:** custom `LN` module (`eps=1e-5`, learnable scale `s` and bias `b`), applied pre-residual
- **Final norm:** `LN` (`fn`)
- **LM head:** `nn.Linear(emb_dim, vocab_size, bias=False)` → `head.weight`; **not tied** to `tok.weight`
- **Activation:** GELU (tanh approximation, exact `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`)
- **Vocabulary size:** 50,257 (GPT-2 / tiktoken `gpt2`)
- **Context length:** 512
- **Special tokens:** `<|endoftext|>` = id 50256, used as both EOS and PAD (`pad_id = eos_id = 50256`)
- **Forward signature:** `forward(idx)` where `idx` is `[batch, seq]` of token ids; returns logits `[batch, seq, vocab_size]`
- **Weight tying:** None (output projection is a separate parameter matrix)

## 4. Tokenizer Specifications

- **Base tokenizer:** `tiktoken.get_encoding("gpt2")` (Byte-Pair Encoding, 50,257 vocab)
- **Custom BPE option:** `USE_BPE_TOKENIZER = False` in the notebook, so the actual trained models use the GPT-2 tiktoken tokenizer, not a SQL-specific BPE
- **Wrapper class:** `SQLTokenizer(tokenizer, is_bpe, eos_id, pad_id)` with `encode(text)` / `decode(token_ids)`
- **Special handling:** `encode` passes `allowed_special={"<|endoftext|>"}` for the non-BPE path
- **EOS/PAD id:** 50256 (`<|endoftext|>`) used for both
- **Prompt format (instruction-tuned):** `### Instruction:\n{question}\n### SQL:\n{sql}<|endoftext|>`
- **Prompt format (base/pretrained):** `Question: {question}\nSQL: {sql}<|endoftext|>`
- **Loss masking:** targets are `token_ids[1:]`, padding token id `-100` (ignored by cross-entropy)
- **Tokenizer assets on disk:** None saved (no `vocab.json`/`merges.txt`/tokenizer config exported). Tokenizer is instantiated at runtime from `tiktoken`.

**Risk:** The tokenizer is not persisted as portable assets. For release, `vocab.json`/`tokenizer_config.json` equivalents must be exported from tiktoken or the gpt2 encoder files must be bundled.

## 5. Dataset Provenance

| Dataset | Source identifier | Loader | Rows | Columns | Notes |
|---------|-------------------|--------|------|---------|-------|
| WikiSQL | `shahrukhkhan/wikisql` (`train.csv`) | kagglehub `KaggleDatasetAdapter.PANDAS` | 56,355 | `question`, `sql` | Loaded successfully in notebook output |
| Spider | `yuhaitw/spider` (`train.csv`) | kagglehub | shape not shown (load attempted) | unknown | `USE_SPIDER = True`; notebook output only shows WikiSQL shape; Spider load success/failure not visible in captured output |

- **Subset limit:** `SUBSET_LIMIT = 40000` configured but not evidently applied (56,355 samples used)
- **Instruction tuning:** `USE_INSTRUCTION_TUNING = True`; uses `### Instruction:` / `### SQL:` format
- **Curriculum learning:** `USE_CURRICULUM = True`, `CURRICULUM_COMPLEXITY = True`; samples sorted by SQL operator/parenthesis count
- **Synthetic data:** `USE_SYNTHETIC_DATA = False`
- **Train/val split:** 90/10 `random_split` with `generator=manual_seed(42)`; val_size = max(1, 10% of dataset)
- **Evaluation set:** last 500 rows of the WikiSQL dataframe (`ep = ep[-500:]`)
- **Execution DB:** temporary SQLite built from `df.head(1)` (single dummy row, 30 TEXT columns) — not a real SQL database; `WDB` (real WikiSQL `.db`) was `None`
- **Licenses:** Not verified. Kaggle dataset licenses (`shahrukhkhan/wikisql`, `yuhaitw/spider`) must be checked before redistribution. No LICENSE file exists in the project.

**Data leakage concern:** Evaluation uses the last 500 rows of the same dataframe used for training (no separate held-out source; random 90/10 split means train and val come from the same distribution, and the eval set overlaps the training pool). This must be documented as a limitation, not presented as a rigorous benchmark.

## 6. Training-Stage History

1. **Pretraining:** WikiSQL, causal LM objective (`Question: ... SQL: ...`), AdamW (lr=5e-4, weight_decay=0.1), cosine LR with 500 warmup steps, grad accum 4, effective batch 32, AMP, label smoothing 0.1, up to 10 epochs, early stopping patience 3.
2. **Fine-tuning (instruction tuning):** Same data, `### Instruction:` / `### SQL:` format, lr=2e-4, up to 10 epochs.
3. **Spider fine-tuning:** configured (`SPIDER_EPOCHS=3`, lr=1e-4) but not clearly executed in captured output.

**Verified training metrics (from `eval_logs.csv` in the zip):**

| Model | Phase | Epochs | Final Train Loss | Final Val Loss | Final Train PPL | Final Val PPL |
|-------|-------|--------|------------------|----------------|-----------------|---------------|
| 10M | FineTune | 1–10 | 2.2609 | 2.9431 | 9.59 | 18.98 |
| 15M | Pretrain | 3–10 | 2.2414 | 2.9277 | 9.41 | 18.69 |
| 15M | FineTune | 1–4 | 2.2128 | 2.9805 | 9.14 | 19.70 |
| 30M | Pretrain | 1–10 | 2.0125 | 2.9227 | 7.48 | 18.59 |
| 30M | FineTune | 1–4 | 1.9797 | 3.0330 | 7.24 | 20.76 |

**Note:** 10M pretraining logs are absent from `eval_logs.csv` (10M resumed from an existing checkpoint and did "0.00 min" with `tr None | val None`). 15M pretraining starts at epoch 3 (resumed). 30M trained from scratch.

**Verified generation/eval metrics (from `card.csv`):**

| Model | Exact Match | BLEU | Exec Acc |
|-------|-------------|------|----------|
| SQL-GPT-10M | 0.158 / 0.148 | 0.793 / 0.790 | 0.0 / 0.0 |
| SQL-GPT-15M | 0.196 / 0.048 | 0.858 / 0.563 | 0.0 / 0.0 |
| SQL-GPT-30M | 0.264 / 0.076 | 0.918 / 0.675 | 0.0 / 0.0 |

Two rows per model (likely two evaluation runs). **Execution Accuracy = 0.0 for all models** — because the execution DB was a dummy single-row table, not a real SQL database. These metrics are from the notebook's own evaluation cell and must be re-verified under a proper protocol before publication.

**Decoding settings:** `GEN_MAX_TOKENS=60`, `GEN_TEMPERATURE=0.7`, `GEN_TOP_K=50`, `BEAM_SIZE=4`, greedy/multinomial sampling with optional beam search and execution-guided re-ranking.

## 7. Verified vs Unverified vs Unknown

**Verified (from source/checkpoint inspection):**
- Architecture, all hyperparameters, parameter counts (state_dict), checkpoint schemas, tokenizer (tiktoken gpt2), prompt formats, training configs, dataset sources and row counts, train/val split method, evaluation metrics code.

**Unverified (claimed in notebook, not independently confirmed):**
- Spider dataset actually loaded and used (output truncated; `df_sp` shape not shown).
- Whether real WikiSQL `.db` was ever available for execution (`WDB` was `None` in output).
- Exact Spider fine-tuning execution and results.

**Unknown / missing:**
- Real database for execution-evaluation (Spider databases not present).
- Tokenizer asset files on disk (not exported).
- `r` metadata contents (not inspected; present in final checkpoints).
- Original training code outside the notebook (none exists).
- Requirements file / dependency versions beyond `torch`, `tiktoken`, `datasets`, `tqdm`, `tokenizers`, `nltk`, `sacrebleu`, `optuna`, `kagglehub`, `pandas`.

## 8. Missing Artifacts & Undocumented Dependencies

| Missing item | Impact |
|--------------|--------|
| Python source files (`.py`) | All logic is in the notebook; must be refactored into `src/sqlgpt/` |
| `requirements.txt` / `pyproject.toml` | No reproducible install specification |
| Tokenizer artifacts (`vocab.json`, `tokenizer_config.json`) | Not portable; tied to `tiktoken` runtime import |
| Git repository | No version control; must be initialized |
| `.gitignore` | None |
| LICENSE | None; license for model/dataset not chosen |
| Real SQL databases for execution eval | Dummy DB used; exec accuracy = 0.0 is not meaningful |
| Separate held-out test set | Eval reuses training dataframe rows |
| Documentation | None exists |

Undocumented runtime dependencies: `kagglehub` (kaggle API credentials needed), `google.colab` (drive mount cell — Colab-specific, will fail locally).

## 9. Licensing Concerns

- No `LICENSE` file in the project.
- Model weights: trained on WikiSQL (`shahrukhkhan/wikisql`) and possibly Spider (`yuhaitw/spider`) via Kaggle. Kaggle dataset licenses must be reviewed before public weight release.
- Tokenizer: tiktoken GPT-2 (MIT-licensed by OpenAI) — redistributing gpt2 encoder/merges files is generally permissible, but confirm.
- Code: original notebook authored by the user; no third-party code copied into model logic.
- **Action:** Do not select or publish a license until Kaggle dataset terms and the user's intent are confirmed.

## 10. Recommended Release Strategy

1. **Phase 0 (audit)** — complete (this document).
2. **Phase 1 (refactor):** Extract notebook logic into `src/sqlgpt/` (`modeling_sqlgpt.py`, `tokenizer.py`, `checkpoint.py`, `generation.py`, `inference.py`), `configs/`, `pyproject.toml`, `requirements.txt`. Preserve architecture exactly; do not retrain.
3. **Phase 2 (HF models):** Prepare `sqlgpt-10m`, `sqlgpt-15m`, `sqlgpt-30m` repos locally with `model.pt`, `config.json`, tokenizer assets, model cards. Prioritize 10M. **Do not publish without user approval.**
4. **Phase 3 (dataset):** Publish preparation scripts + download instructions only (do not redistribute records until licenses verified).
5. **Phase 4 (eval):** Build `evaluation/` with exact-match, BLEU, execution-accuracy (on a real SQLite DB), invalid-SQL rate, latency. Use identical protocol across checkpoints.
6. **Phase 5 (compare):** Evaluate all three checkpoints under identical conditions; write `docs/checkpoint_comparison.md`.
7. **Phase 6 (Space):** Gradio `sqlgpt-playground` using 10M on CPU.
8. **Phase 7 (quality):** Tests, `.gitignore`, reproducibility config, `docs/release_checklist.md`.
9. **Phase 8 (release):** Root `README.md`, all docs, final report. Publish only after explicit user approval.

**Blocking constraint:** The user's environment is CPU-only with 7.4 GiB RAM (259 MiB free) and no CUDA. The 30M checkpoint (~932 MB file, ~79M params) and 15M (~600 MB) may not load comfortably alongside the OS. Inference testing must be limited to 10M (~427 MB file) and only if RAM permits; otherwise, verification is limited to checkpoint-loading metadata (already done) without forward passes. No inference or training will be executed per user instruction.

---

## Environment Snapshot

- OS: Kali Linux 7.1.5+kali-amd64
- Python: 3.14.8
- PyTorch: 2.15.0+cpu (CPU only, no CUDA)
- CPU: 4 cores
- RAM: 7.4 GiB total, ~259 MiB free at inspection time
- Disk: 119 GiB available on `/home`
- No GPU, no `nvidia-smi`
- Pip environment is externally managed (`--break-system-packages` needed)
