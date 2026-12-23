"""Invalid SQL rate metric."""

from __future__ import annotations

from typing import List


def invalid_sql_rate(predictions: List[str]) -> float:
    """Fraction of outputs that do not begin with a SQL keyword."""
    if not predictions:
        return 0.0
    sql_starts = ("SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "CREATE", "DROP")
    invalid = 0
    for p in predictions:
        s = p.strip().upper()
        if not s or not s.startswith(sql_starts):
            invalid += 1
    return invalid / len(predictions)
