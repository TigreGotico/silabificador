"""Every xfail in tests/ names an open or tracked issue as ``#<number>``."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_xfail_issues  # noqa: E402


def test_every_xfail_reason_names_an_issue():
    marks, failures = check_xfail_issues.check()
    assert marks
    assert failures == []


def test_every_engine_gap_in_the_edge_cases_names_an_issue():
    entries = json.loads((ROOT / "tests" / "edge_cases.json").read_text(encoding="utf-8"))["entries"]
    assert [e["word"] for e in entries if "engine_gap" in e and not re.search(r"#\d+", e["engine_gap"])] == []
