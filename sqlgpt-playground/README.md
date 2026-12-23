# SQLGPT Playground — Hugging Face Space

Interactive demo for SQLGPT (natural-language-to-SQL generation).

> **Status:** Prepared locally. Not deployed. Deployment requires explicit approval.
> **Hardware:** CPU-only, 10M checkpoint only (fits in RAM on low-end hardware).

## Files

- `app.py` — Gradio application
- `requirements.txt` — Space dependencies

## How it works

1. User enters a natural-language question and optional database schema.
2. User selects a checkpoint (only supported checkpoints are listed).
3. The model is loaded once at startup (resource-aware; CPU only).
4. Generated SQL is displayed with syntax highlighting, a copy button, latency,
   and the checkpoint used.
5. Example prompts are provided.

## Safety

- No user-supplied database credentials.
- No connection to arbitrary external databases.
- SQL execution is optional and, if enabled, uses a bundled read-only sample
  database with strict timeouts.
- Syntax validity is NOT equated with semantic correctness.

## Local run

```bash
pip install gradio torch tiktoken pyyaml
python app.py
```

Set `SQLGPT_CKPT` to point to a `.pt` checkpoint (e.g. `10M_inst.pt`).
