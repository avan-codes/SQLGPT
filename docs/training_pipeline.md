# SQLGPT Training Pipeline

Training logic lives in the original notebook
`SQLGPT_from_scratch_Completed.ipynb`. This document describes the pipeline as
implemented there; it has NOT been re-executed in this environment (CPU-only,
weak laptop).

## Hyperparameters (notebook)

| Setting | Value |
|---------|-------|
| max_length / context_length | 512 |
| dropout | 0.1 |
| weight_decay | 0.1 |
| label_smoothing | 0.1 |
| use_amp | True |
| use_bpe_tokenizer | False (tiktoken gpt2) |
| num_epochs (pretrain) | 10 |
| batch_size | 8 |
| grad_accum_steps | 4 (effective batch 32) |
| learning_rate | 5e-4 |
| warmup_steps | 500 |
| lr_decay_style | cosine |
| early_stop_patience | 3 |
| save_best_only | True |
| ft_epochs | 10 |
| ft_learning_rate | 2e-4 |
| spider_epochs | 3 |
| spider_learning_rate | 1e-4 |
| use_instruction_tuning | True |
| use_curriculum | True |
| use_curriculum_complexity | True |
| use_synthetic_data | False |
| subset_limit | 40,000 |

## Stages

1. **Data loading** — WikiSQL (`shahrukhkhan/wikisql`, `train.csv`) via kagglehub;
   Spider (`yuhaitw/spider`) configured but load unconfirmed. 56,355 WikiSQL rows
   observed.
2. **Tokenizer** — tiktoken GPT-2 (50,257 vocab). `<|endoftext|>` (50256) used as
   both EOS and PAD.
3. **Dataset formatting** —
   - Base: `Question: {q}\nSQL: {s}<|endoftext|>`
   - Instruction: `### Instruction:\n{q}\n### SQL:\n{s}<|endoftext|>`
   - Targets shifted by one token; padding id `-100`.
4. **Train/val split** — 90/10 `random_split` with `manual_seed(42)`.
5. **Pretraining** — causal LM on WikiSQL, AdamW, cosine LR + warmup, AMP,
   gradient accumulation, label smoothing, up to 10 epochs, early stopping.
6. **Instruction fine-tuning** — lr=2e-4, up to 10 epochs, same data, instruction
   format.
7. **Checkpoint saving** — `torch.save({"m": state_dict, "c": config, "r": results})`
   for final checkpoints; `{"m","o","sc","e","tr","val"}` for epoch checkpoints.

## Verified training metrics (from eval_logs.csv in the model zips)

| Model | Phase | Epochs | Final Train Loss | Final Val Loss | Train PPL | Val PPL |
|-------|-------|--------|------------------|----------------|-----------|---------|
| 10M | FineTune | 1–10 | 2.2609 | 2.9431 | 9.59 | 18.98 |
| 15M | Pretrain | 3–10 | 2.2414 | 2.9277 | 9.41 | 18.69 |
| 15M | FineTune | 1–4 | 2.2128 | 2.9805 | 9.14 | 19.70 |
| 30M | Pretrain | 1–10 | 2.0125 | 2.9227 | 7.48 | 18.59 |
| 30M | FineTune | 1–4 | 1.9797 | 3.0330 | 7.24 | 20.76 |

Note: 10M pretraining logs are absent (resumed from existing checkpoint, "0.00 min").
15M pretraining resumed at epoch 3. 30M trained from scratch.

## Data-leakage limitation
The notebook's evaluation set was the last 500 rows of the same dataframe used for
training (random 90/10 split means train and val share the distribution). This is not
a rigorous held-out benchmark.

## Checkpoint schemas
- **Final** (`m`, `c`, `r`): `10M_inst.pt`, `15M_inst.pt`, `30M_inst.pt`
- **Epoch** (`m`, `o`, `sc`, `e`, `tr`, `val`): `*_pretrained_e*.pt`, `*_inst_e5.pt`

## Reproducibility
The pipeline has not been re-run in this environment. To reproduce, you would need
kagglehub credentials, network access to download WikiSQL/Spider, and a GPU for
reasonable training time. No retraining is planned unless required.
