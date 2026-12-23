"""Execution Accuracy metric using the sandboxed SQL executor."""

from __future__ import annotations

from typing import List, Optional

from sql_executor import SQLExecutor, ExecutionResult


def execution_accuracy(
    predictions: List[str],
    references: List[str],
    executor: SQLExecutor,
) -> float:
    """Fraction of predicted SQL that executes successfully against the test DB.

    Does NOT compare results to reference SQL — only checks executability.
    For test-suite execution accuracy (compare result sets), use
    `execution_accuracy_with_reference`.
    """
    if not predictions:
        return 0.0
    ok = 0
    for pred in predictions:
        res = executor.execute(pred)
        if res.success:
            ok += 1
    return ok / len(predictions)


def execution_accuracy_with_reference(
    predictions: List[str],
    references: List[str],
    executor: SQLExecutor,
) -> float:
    """Test-suite execution accuracy: predicted SQL executes AND returns the
    same row set as the reference SQL."""
    if not predictions:
        return 0.0
    ok = 0
    for pred, ref in zip(predictions, references):
        res_pred = executor.execute(pred)
        res_ref = executor.execute(ref)
        if res_pred.success and res_ref.success and res_pred.rows == res_ref.rows:
            ok += 1
    return ok / len(predictions)


def collect_execution_results(
    predictions: List[str],
    executor: SQLExecutor,
) -> List[ExecutionResult]:
    return [executor.execute(p) for p in predictions]
