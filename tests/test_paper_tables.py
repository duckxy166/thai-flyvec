"""The numbers in the paper's tables are the numbers in `results/`."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("make_paper_tables", ROOT / "scripts" / "make_paper_tables.py")
tables = importlib.util.module_from_spec(spec)
sys.modules["make_paper_tables"] = tables
spec.loader.exec_module(tables)


def test_signed_uses_a_real_minus_sign():
    assert tables.signed(0.0364) == "+0.036"
    assert tables.signed(-0.1214) == "\u22120.121"
    assert tables.signed(0.0) == "+0.000"


def test_every_generated_row_is_in_the_paper():
    paper = set(line.strip() for line in (ROOT / "docs" / "paper" / "paper.md").read_text(encoding="utf-8").splitlines())
    for name, make in tables.TABLES.items():
        rows = make(ROOT / "results")
        assert len(rows) > 2, name
        missing = [row for row in rows[2:] if row not in paper]
        assert not missing, f"{name}: {missing[:2]}"


def test_main_table_marks_the_best_binary_and_dense_model():
    rows = tables.main_table(ROOT / "results")
    simlex = {row.split("|")[1].strip(): row.split("|")[3].strip() for row in rows[2:]}
    assert simlex["word2vec binary *k* = 32"].startswith("**") and simlex["fastText"].startswith("**")
    assert not simlex["FlyVec *k* = 8"].startswith("**")
