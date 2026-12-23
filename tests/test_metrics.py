"""Unit tests for SQL normalization and metrics placeholders."""

import pytest

from sqlgpt.inference import extract_sql


def test_extract_sql_instruction_format():
    text = "### Instruction:\nFind users\n### SQL:\nSELECT * FROM users;<|endoftext|>"
    assert extract_sql(text) == "SELECT * FROM users;"


def test_extract_sql_base_format():
    text = "Question: Find users\nSQL:SELECT id FROM t"
    assert extract_sql(text) == "SELECT id FROM t"


def test_extract_sql_no_marker():
    text = "SELECT 1 FROM dual"
    assert extract_sql(text) == "SELECT 1 FROM dual"


def test_extract_sql_strips_eos():
    text = "### SQL:\nSELECT 1<|endoftext|>"
    assert extract_sql(text) == "SELECT 1"
