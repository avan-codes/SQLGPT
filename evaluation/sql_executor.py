"""SQL execution safeguards for evaluating generated SQL.

Runs generated queries only against isolated, read-only SQLite databases.
Destructive statements are blocked. No network, no filesystem access, no
production database connections.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, List, Optional

# Destructive / dangerous SQL keywords that must never be executed.
BLOCKED_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE",
    "REPLACE", "ATTACH", "DETACH", "VACUUM", "PRAGMA", "GRANT", "REVOKE",
    "EXEC", "EXECUTE", "LOAD", "INTO OUTFILE", "INTO DUMPFILE",
]

# Read-only statement starters that are permitted.
ALLOWED_STARTS = ("SELECT", "WITH", "EXPLAIN")


@dataclass
class ExecutionResult:
    success: bool
    rows: Optional[List[tuple]] = None
    error: Optional[str] = None
    statement_type: Optional[str] = None
    blocked: bool = False


def statement_type(sql: str) -> str:
    stripped = sql.lstrip()
    match = re.match(r"([A-Za-z]+)", stripped)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"


def is_blocked(sql: str) -> bool:
    upper = sql.upper()
    for kw in BLOCKED_KEYWORDS:
        if re.search(r"\b" + re.escape(kw) + r"\b", upper):
            return True
    return False


def is_read_only(sql: str) -> bool:
    stype = statement_type(sql)
    return stype in ALLOWED_STARTS and not is_blocked(sql)


class SQLExecutor:
    """Executes SQL against an isolated read-only SQLite database.

    Safeguards:
      - Read-only URI mode (`mode=ro`).
      - Only SELECT / WITH / EXPLAIN permitted.
      - Destructive keywords blocked.
      - Query timeout (best-effort in SQLite).
      - Row limit to prevent runaway result sets.
      - No filesystem or network access (URI disallows it).
      - Fresh connection per query; database not modified.
    """

    def __init__(self, db_path: str, timeout_seconds: int = 10, max_rows: int = 1000):
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Database not found: {db_path}")
        self.db_path = os.path.abspath(db_path)
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows

    def execute(self, sql: str) -> ExecutionResult:
        if not sql or not sql.strip():
            return ExecutionResult(success=False, error="Empty SQL statement")

        stype = statement_type(sql)

        if not is_read_only(sql):
            return ExecutionResult(
                success=False,
                error=f"Statement type '{stype}' is not permitted (read-only only)",
                statement_type=stype,
                blocked=is_blocked(sql),
            )

        # Open read-only. URI mode=ro prevents any writes; ?mode=ro.
        uri = f"file:{self.db_path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            conn.execute("PRAGMA query_only = ON")
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchmany(self.max_rows)
            cur.close()
            conn.close()
            return ExecutionResult(
                success=True,
                rows=rows,
                statement_type=stype,
            )
        except sqlite3.Error as e:
            return ExecutionResult(
                success=False,
                error=str(e),
                statement_type=stype,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                error=f"Unexpected error: {e}",
                statement_type=stype,
            )


__all__ = ["SQLExecutor", "ExecutionResult", "is_blocked", "is_read_only", "statement_type"]
