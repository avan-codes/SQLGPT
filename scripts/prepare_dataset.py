"""SQLGPT dataset preparation pipeline.

Prepares training / validation / test splits for SQLGPT from source datasets
(WikiSQL, optionally Spider) into a standardized JSONL schema.

IMPORTANT: This script only *prepares* data locally. It does NOT redistribute
any dataset records. Before publishing, verify the redistribution rights of
WikiSQL (`shahrukhkhan/wikisql`) and Spider (`yuhaitw/spider`) on Kaggle.

Output schema (per record):
{
  "id": "example_001",
  "question": "Find customers from India",
  "schema": "customers(id, name, country)",
  "reference_sql": "SELECT name FROM customers WHERE country = 'India'",
  "db_id": "wikisql",
  "difficulty": "easy",
  "source": "shahrukhkhan/wikisql"
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from typing import Dict, List, Optional

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


def load_config(path: str) -> Dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required to read configs. pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def stable_id(prefix: str, question: str, sql: str, idx: int) -> str:
    h = hashlib.sha256(
        f"{prefix}|{question}|{sql}|{idx}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{prefix}_{h}_{idx:05d}"


def estimate_difficulty(sql: str) -> str:
    """Rough difficulty heuristic based on SQL operator count."""
    upper = sql.upper()
    ops = ["SELECT", "WHERE", "JOIN", "GROUP BY", "ORDER BY", "HAVING", "UNION"]
    count = sum(upper.count(kw) for kw in ops)
    parens = sql.count("(") + sql.count(")")
    score = count + parens * 0.5
    if score <= 2:
        return "easy"
    if score <= 5:
        return "medium"
    return "hard"


def prepare_record(
    prefix: str,
    question: str,
    sql: str,
    source: str,
    db_id: Optional[str] = None,
    idx: int = 0,
    schema_hint: Optional[str] = None,
) -> Dict:
    return {
        "id": stable_id(prefix, question, sql, idx),
        "question": question.strip(),
        "schema": schema_hint or "",
        "reference_sql": sql.strip(),
        "db_id": db_id or prefix,
        "difficulty": estimate_difficulty(sql),
        "source": source,
    }


def write_jsonl(records: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_wikisql() -> List[Dict]:
    """Load WikiSQL via kagglehub if available; otherwise return empty list.

    Returns records in the standard schema with source attribution.
    """
    records: List[Dict] = []
    try:
        import kagglehub  # type: ignore
        from kagglehub import KaggleDatasetAdapter  # type: ignore
        import pandas as pd

        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS, "shahrukhkhan/wikisql", "train.csv"
        )
        for i, row in df.iterrows():
            q = str(row.get("question", "")).strip()
            s = str(row.get("sql", "")).strip()
            if not q or not s:
                continue
            records.append(
                prepare_record("wikisql", q, s, "shahrukhkhan/wikisql", idx=i)
            )
    except Exception as e:
        print(f"[warn] Could not load WikiSQL via kagglehub: {e}", file=sys.stderr)
    return records


def load_spider() -> List[Dict]:
    """Load Spider via kagglehub if available; otherwise return empty list."""
    records: List[Dict] = []
    try:
        import kagglehub  # type: ignore
        from kagglehub import KaggleDatasetAdapter  # type: ignore
        import pandas as pd

        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS, "yuhaitw/spider", "train.csv"
        )
        for i, row in df.iterrows():
            q = str(row.get("question", "")).strip()
            s = str(row.get("sql", "")).strip()
            if not q or not s:
                continue
            records.append(
                prepare_record("spider", q, s, "yuhaitw/spider", db_id=row.get("db_id"), idx=i)
            )
    except Exception as e:
        print(f"[warn] Could not load Spider via kagglehub: {e}", file=sys.stderr)
    return records


def deduplicate(records: List[Dict]) -> List[Dict]:
    seen = set()
    out = []
    for rec in records:
        key = (rec["question"], rec["reference_sql"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def split_records(records: List[Dict], train_frac: float = 0.9, seed: int = 42):
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_n = int(train_frac * n)
    train = shuffled[:train_n]
    val = shuffled[train_n:]
    # Test split: hold out a separate slice from validation to avoid leakage.
    test_n = max(1, int(0.1 * len(val)))
    test = val[:test_n]
    val = val[test_n:]
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description="Prepare SQLGPT dataset splits")
    parser.add_argument("--config", default="configs/sqlgpt_10m.yaml")
    parser.add_argument("--output-dir", default="sqlgpt-dataset/data")
    parser.add_argument("--use-spider", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.9)
    args = parser.parse_args()

    cfg = load_config(args.config)
    training = cfg.get("training", {})
    use_spider = args.use_spider or training.get("use_spider", False)
    subset_limit = training.get("subset_limit")

    print("Loading WikiSQL ...")
    records = load_wikisql()
    print(f"  WikiSQL records: {len(records)}")

    if use_spider:
        print("Loading Spider ...")
        spider_records = load_spider()
        print(f"  Spider records: {len(spider_records)}")
        records.extend(spider_records)

    # Apply subset limit if configured (matches notebook intent).
    if subset_limit and len(records) > subset_limit:
        records = records[:subset_limit]
        print(f"  Trimmed to subset limit: {subset_limit}")

    # Deduplicate exact (question, sql) pairs.
    before = len(records)
    records = deduplicate(records)
    print(f"  After dedup: {len(records)} (removed {before - len(records)})")

    train, val, test = split_records(records, train_frac=args.train_frac, seed=args.seed)
    print(f"  Splits: train={len(train)} val={len(val)} test={len(test)}")

    os.makedirs(args.output_dir, exist_ok=True)
    write_jsonl(train, os.path.join(args.output_dir, "train.jsonl"))
    write_jsonl(val, os.path.join(args.output_dir, "validation.jsonl"))
    write_jsonl(test, os.path.join(args.output_dir, "test.jsonl"))

    # Write a small manifest for provenance.
    manifest = {
        "source_wikisql": "shahrukhkhan/wikisql (train.csv)",
        "source_spider": "yuhaitw/spider (train.csv)" if use_spider else None,
        "subset_limit": subset_limit,
        "seed": args.seed,
        "train_frac": args.train_frac,
        "splits": {
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "total": len(records),
        },
        "deduplicated": True,
        "note": "Verify Kaggle dataset licenses before redistributing any records.",
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote splits to {args.output_dir}/")
    print("  train.jsonl, validation.jsonl, test.jsonl, manifest.json")
    print("NOTE: Do not redistribute records until Kaggle dataset licenses are verified.")


if __name__ == "__main__":
    main()
