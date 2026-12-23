"""SQLGPT inference example.

Loads a SQLGPT checkpoint and generates SQL from a natural-language question
and an optional schema.

Run:
    python examples/inference.py

Set SQLGPT_CKPT to the path of a .pt checkpoint, e.g.:
    SQLGPT_CKPT=../10M_inst.pt python examples/inference.py
"""

import os
import sys

# Allow running from the model repo directory: add parent to path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from sqlgpt import SQLGPT  # noqa: E402


def main():
    ckpt = os.environ.get("SQLGPT_CKPT")
    if not ckpt:
        # Default: look for a checkpoint next to this repo.
        candidates = [
            os.path.join("..", "..", "10M_inst.pt"),
            os.path.join("..", "..", "SQLGPT_10M.pt"),
        ]
        ckpt = next((c for c in candidates if os.path.exists(c)), None)
    if not ckpt:
        print("No checkpoint found. Set SQLGPT_CKPT env var.")
        return

    model = SQLGPT.from_pretrained(checkpoint_path=ckpt, device="cpu")

    question = "Find all customers from India"
    schema = "customers(id, name, country)"

    result = model.generate(question=question, schema=schema)

    print("Question:", result.question)
    print("Schema:  ", result.schema)
    print("Generated text:", result.generated_text)
    print("Extracted SQL:", result.extracted_sql)


if __name__ == "__main__":
    main()
