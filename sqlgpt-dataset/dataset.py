"""SQLGPT dataset loading script for Hugging Face Hub.

Loads the prepared SQLGPT dataset from a local directory or the Hub.

Usage:
    from dataset import SQLGPTDataset
    ds = SQLGPTDataset("sqlgpt-dataset/data")
    train = ds.load_split("train")

Or via Hugging Face datasets (once published):
    from datasets import load_dataset
    dataset = load_dataset("YOUR_USERNAME/sqlgpt-dataset")
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional


class SQLGPTDataset:
    """SQLGPT train/validation/test dataset loader.

    Reads JSONL files produced by scripts/prepare_dataset.py.
    Each record follows the standardized schema:

        {
          "id": str,
          "question": str,
          "schema": str,
          "reference_sql": str,
          "db_id": str,
          "difficulty": str,   # easy / medium / hard
          "source": str        # original dataset source
        }
    """

    def __init__(self, data_dir: str):
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        self.data_dir = data_dir

    def _load_split(self, split: str) -> List[Dict]:
        path = os.path.join(self.data_dir, f"{split}.jsonl")
        if not os.path.exists(path):
            return []
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def load_train(self) -> List[Dict]:
        return self._load_split("train")

    def load_validation(self) -> List[Dict]:
        return self._load_split("validation")

    def load_test(self) -> List[Dict]:
        return self._load_split("test")

    def load_all(self) -> Dict[str, List[Dict]]:
        return {
            "train": self.load_train(),
            "validation": self.load_validation(),
            "test": self.load_test(),
        }

    def manifest(self) -> Optional[Dict]:
        path = os.path.join(self.data_dir, "manifest.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def stats(self) -> Dict[str, int]:
        data = self.load_all()
        return {k: len(v) for k, v in data.items()}


def load_dataset_local(data_dir: str = "sqlgpt-dataset/data") -> SQLGPTDataset:
    """Convenience constructor."""
    return SQLGPTDataset(data_dir)
