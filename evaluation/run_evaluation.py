"""SQLGPT evaluation entry point.

Usage:
    python evaluation/run_evaluation.py --config configs/evaluation.yaml --checkpoint path/to/10M_inst.pt

Evaluates a single checkpoint under the frozen evaluation protocol and writes
results to evaluation/results/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import yaml

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("evaluation"))

from sqlgpt import SQLGPT  # noqa: E402
from sqlgpt.tokenizer import SQLTokenizer  # noqa: E402
from metrics import (  # noqa: E402
    exact_match,
    invalid_sql_rate,
    empty_output_rate,
    truncated_output_rate,
    bleu_score,
    perplexity_from_loss,
)
from metrics.execution_accuracy import execution_accuracy  # noqa: E402
from sql_executor import SQLExecutor  # noqa: E402
from error_analysis import analyze_errors  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompts(examples: List[dict], prompt_format: str = "instruction") -> List[str]:
    prompts = []
    for ex in examples:
        q = ex.get("question", "")
        schema = ex.get("schema", "")
        if prompt_format == "instruction":
            if schema:
                prompts.append(f"### Instruction:\n{q}\nSchema: {schema}\n### SQL:\n")
            else:
                prompts.append(f"### Instruction:\n{q}\n### SQL:\n")
        else:
            if schema:
                prompts.append(f"Question: {q}\nSchema: {schema}\nSQL:")
            else:
                prompts.append(f"Question: {q}\nSQL:")
    return prompts


def run_evaluation(config_path: str, checkpoint_path: str, device: str = "cpu"):
    config = load_config(config_path)
    eval_cfg = config.get("evaluation", {})
    gen_cfg = eval_cfg.get("generation", {})

    # Load model.
    model = SQLGPT.from_pretrained(
        checkpoint_path=checkpoint_path,
        device=device,
    )
    tok = model.tokenizer

    # Load test examples.
    test_path = os.path.join("sqlgpt-dataset", "data", "test.jsonl")
    examples = []
    if os.path.exists(test_path):
        with open(test_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
    num_examples = min(eval_cfg.get("num_examples", 200), len(examples))
    examples = examples[:num_examples]

    prompts = build_prompts(examples, eval_cfg.get("prompt_format", "instruction"))
    references = [ex.get("reference_sql", "") for ex in examples]
    schemas = [ex.get("schema", "") for ex in examples]

    # Generation + timing.
    predictions = []
    latencies = []
    from sqlgpt.generation import GenerationConfig, generate

    gen_config = GenerationConfig(
        max_new_tokens=gen_cfg.get("max_new_tokens", 60),
        temperature=gen_cfg.get("temperature", 0.7),
        top_k=gen_cfg.get("top_k", 50),
        top_p=gen_cfg.get("top_p"),
        beam_size=gen_cfg.get("beam_size", 4),
        eos_token_id=gen_cfg.get("eos_token_id", 50256),
        do_sample=gen_cfg.get("do_sample", True),
    )

    for prompt in prompts:
        start = time.perf_counter()
        out = generate(model.model, tok, prompt, config=gen_config, device=device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies.append(elapsed_ms)
        extracted = model.__class__  # placeholder
        # extract SQL
        text = out.text
        if "### SQL:" in text:
            sql = text.split("### SQL:")[-1]
        elif "SQL:" in text:
            sql = text.split("SQL:")[-1]
        else:
            sql = text
        sql = sql.replace("<|endoftext|>", "").strip()
        predictions.append(sql)

    # Metrics.
    em = exact_match(predictions, references)
    inv = invalid_sql_rate(predictions)
    emp = empty_output_rate(predictions)
    trc = truncated_output_rate(predictions)
    bl = bleu_score(predictions, references)

    # Execution accuracy (if a test DB is available).
    ea = None
    db_path = os.path.join("sqlgpt-dataset", "data", "test.db")
    if os.path.exists(db_path):
        executor = SQLExecutor(
            db_path,
            timeout_seconds=eval_cfg.get("execution", {}).get("timeout_seconds", 10),
            max_rows=eval_cfg.get("execution", {}).get("max_rows", 1000),
        )
        ea = execution_accuracy(predictions, references, executor)

    # Latency stats.
    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)
    avg_latency = sum(latencies_sorted) / n if n else 0.0
    p95 = latencies_sorted[int(0.95 * (n - 1))] if n else 0.0
    median = latencies_sorted[n // 2] if n else 0.0

    results = {
        "model": os.path.basename(checkpoint_path),
        "checkpoint": checkpoint_path,
        "device": device,
        "num_examples": num_examples,
        "prompt_format": eval_cfg.get("prompt_format", "instruction"),
        "generation_config": {
            "max_new_tokens": gen_config.max_new_tokens,
            "temperature": gen_config.temperature,
            "top_k": gen_config.top_k,
            "beam_size": gen_config.beam_size,
        },
        "metrics": {
            "exact_match": em,
            "invalid_sql_rate": inv,
            "empty_output_rate": emp,
            "truncated_output_rate": trc,
            "bleu": bl,
            "execution_accuracy": ea,
        },
        "latency_ms": {
            "avg": avg_latency,
            "median": median,
            "p95": p95,
        },
    }

    # Write results.
    results_dir = os.path.join("evaluation", "results")
    os.makedirs(results_dir, exist_ok=True)
    safe_name = os.path.basename(checkpoint_path).replace(".pt", "").replace("/", "_")
    out_path = os.path.join(results_dir, f"{safe_name}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Failure cases for error analysis.
    cases = []
    for ex, pred, ref in zip(examples, predictions, references):
        cases.append(
            {
                "id": ex.get("id", ""),
                "question": ex.get("question", ""),
                "schema": ex.get("schema", ""),
                "reference_sql": ref,
                "predicted_sql": pred,
                "normalized_prediction": pred,
                "execution_success": ea is not None and ea > 0,  # placeholder
                "execution_error": None,
            }
        )
    analyze_errors(cases, os.path.join(results_dir, "failure_cases.json"))

    print(json.dumps(results, indent=2))
    print(f"\nResults written to {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a SQLGPT checkpoint")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_evaluation(args.config, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
