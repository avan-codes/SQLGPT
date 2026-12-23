"""Error analysis for SQLGPT predictions.

Categorizes errors into SELECT / FROM / WHERE / JOIN / GROUP BY / HAVING /
Aggregation / ORDER BY / LIMIT / Subqueries / Schema linking / Generalization
and saves representative failure cases.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import List, Optional


@dataclass
class ErrorCase:
    id: str
    question: str
    schema: str
    reference_sql: str
    predicted_sql: str
    normalized_prediction: str
    execution_success: bool
    execution_error: Optional[str]
    error_category: str


def categorize_error(
    question: str,
    schema: str,
    reference_sql: str,
    predicted_sql: str,
    exec_success: bool,
) -> str:
    """Heuristic error categorization based on structural comparison."""
    ref_upper = reference_sql.upper()
    pred_upper = predicted_sql.upper()

    if not predicted_sql.strip():
        return "Empty Output"

    # SELECT: column selection differs
    ref_select = re.search(r"SELECT\s+(.+?)\s+FROM", ref_upper)
    pred_select = re.search(r"SELECT\s+(.+?)\s+FROM", pred_upper)
    if ref_select and pred_select:
        if ref_select.group(1).strip() != pred_select.group(1).strip():
            return "SELECT"

    # FROM: table selection differs
    ref_from = re.findall(r"FROM\s+(\w+)", ref_upper)
    pred_from = re.findall(r"FROM\s+(\w+)", pred_upper)
    if ref_from != pred_from:
        return "FROM"

    # WHERE: filter differences
    if "WHERE" in ref_upper and "WHERE" not in pred_upper:
        return "WHERE"
    if "WHERE" in pred_upper and "WHERE" not in ref_upper:
        return "WHERE"

    # JOIN
    if "JOIN" in ref_upper and "JOIN" not in pred_upper:
        return "JOIN"
    if "JOIN" in pred_upper and "JOIN" not in ref_upper:
        return "JOIN"

    # GROUP BY / HAVING
    if "GROUP BY" in ref_upper and "GROUP BY" not in pred_upper:
        return "GROUP BY"
    if "HAVING" in ref_upper and "HAVING" not in pred_upper:
        return "HAVING"

    # Aggregation
    agg = ("COUNT", "SUM", "AVG", "MIN", "MAX")
    if any(a in ref_upper for a in agg) and not any(a in pred_upper for a in agg):
        return "Aggregation"

    # ORDER BY
    if "ORDER BY" in ref_upper and "ORDER BY" not in pred_upper:
        return "ORDER BY"

    # LIMIT
    if "LIMIT" in ref_upper and "LIMIT" not in pred_upper:
        return "LIMIT"

    # Subqueries
    if ref_upper.count("SELECT") > 1 and pred_upper.count("SELECT") <= 1:
        return "Subqueries"

    # Schema linking: tables in prediction not in schema
    schema_tables = re.findall(r"\b(\w+)\s*\(", schema.upper())
    pred_tables = re.findall(r"FROM\s+(\w+)", pred_upper)
    if pred_tables and schema_tables:
        if not any(t in [s.upper() for s in schema_tables] for t in pred_tables):
            return "Schema linking"

    if not exec_success:
        return "Execution error"

    return "Generalization"


def analyze_errors(
    cases: List[dict],
    output_path: str = "evaluation/results/failure_cases.json",
) -> List[ErrorCase]:
    """Analyze a list of prediction cases and save failure cases."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    error_cases: List[ErrorCase] = []
    for i, case in enumerate(cases):
        pred = case.get("predicted_sql", "")
        ref = case.get("reference_sql", "")
        exec_success = case.get("execution_success", False)
        exec_error = case.get("execution_error")
        category = categorize_error(
            case.get("question", ""),
            case.get("schema", ""),
            ref,
            pred,
            exec_success,
        )
        ec = ErrorCase(
            id=case.get("id", f"case_{i}"),
            question=case.get("question", ""),
            schema=case.get("schema", ""),
            reference_sql=ref,
            predicted_sql=pred,
            normalized_prediction=case.get("normalized_prediction", pred),
            execution_success=exec_success,
            execution_error=exec_error,
            error_category=category,
        )
        error_cases.append(ec)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([asdict(ec) for ec in error_cases], f, indent=2)

    return error_cases
