"""Release preparation script.

Copies verified artifacts into the Hugging Face model repository directories and
records SHA-256 checksums. Does NOT publish anything — that requires explicit
approval.

Usage:
    python scripts/prepare_release.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("."))

from sqlgpt.checkpoint import inspect_checkpoint  # noqa: E402

CHECKPOINT_DIR = "/home/pranjal/.hermes/cache/scratch/sqlgpt_models/SQL_GPT_Models"

# Which final checkpoint to release per variant.
RELEASE_CKPTS = {
    "sqlgpt-10m": "10M_inst.pt",
    "sqlgpt-15m": "15M_inst.pt",
    "sqlgpt-30m": "30M_inst.pt",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare():
    manifest = {}
    for repo, ckpt_name in RELEASE_CKPTS.items():
        src = os.path.join(CHECKPOINT_DIR, ckpt_name)
        if not os.path.exists(src):
            print(f"[skip] {repo}: checkpoint {src} not found")
            continue

        info = inspect_checkpoint(src)
        manifest[repo] = {
            "checkpoint_file": ckpt_name,
            "checkpoint_path": src,
            "schema": info.schema,
            "sha256": info.sha256,
            "num_state_dict_tensors": info.num_state_dict_tensors,
            "has_config": info.has_config,
            "config": (
                {
                    "vocab_size": info.config.vocab_size,
                    "context_length": info.config.context_length,
                    "emb_dim": info.config.emb_dim,
                    "n_heads": info.config.n_heads,
                    "n_layers": info.config.n_layers,
                }
                if info.config
                else None
            ),
        }
        print(f"[ok] {repo}: {ckpt_name} sha256={info.sha256}")

    os.makedirs("evaluation/results", exist_ok=True)
    with open("evaluation/results/checkpoint_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nRelease manifest written to evaluation/results/checkpoint_manifest.json")
    print("To copy weights into a model repo (local only, no publish):")
    print("  cp <checkpoint> sqlgpt-10m/model.pt   # then add .gitignore entry")


if __name__ == "__main__":
    prepare()
