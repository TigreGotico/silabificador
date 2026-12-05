"""Check that every xfail under tests/ names an issue as ``#<number>``.

``--open-only FILE`` (one number per line) also requires one number to be open.
A reason that is not a literal is ``<dynamic>`` and is not checked.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _reasons(node, call, dicts):
    value = next((k.value for k in call.keywords if k.arg == "reason"), None) if call else None
    if value is None and call and call.args and isinstance(node.value, ast.Name):
        value = call.args[0]  # pytest.xfail("reason")
    if value is None:
        return [None]
    if isinstance(value, ast.Constant):
        return [value.value]
    if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id in dicts:
        return dicts[value.value.id]
    return ["<dynamic>"]


def xfail_marks(tests_dir=ROOT / "tests"):
    """Yield (path, line, reasons); reasons is [None] for a mark with no reason."""
    for path in sorted(Path(tests_dir).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        dicts = {n.targets[0].id: [v.value for v in n.value.values if isinstance(v, ast.Constant)]
                 for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)}
        calls = {id(n.func): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "xfail":
                yield path, node.lineno, _reasons(node, calls.get(id(node)), dicts)


def check(open_numbers=None, tests_dir=ROOT / "tests"):
    """Return (marks, failing); failing holds (path, line, reason) for each bad reason."""
    marks = list(xfail_marks(tests_dir))
    failing = []
    for path, line, reasons in marks:
        for reason in reasons:
            numbers = set(re.findall(r"#(\d+)", reason or ""))
            ok = reason == "<dynamic>" or (numbers and (open_numbers is None or numbers & open_numbers))
            if not ok:
                failing.append((path, line, reason))
    return marks, failing


if __name__ == "__main__":
    numbers = set(Path(sys.argv[2]).read_text().split()) if sys.argv[1:2] == ["--open-only"] else None
    marks, failing = check(numbers)
    for path, line, reasons in marks:
        print("\n".join(f"{path.relative_to(ROOT)}:{line} {r}" for r in reasons))
    print(f"xfail marks read: {len(marks)}, failing reasons: {len(failing)}")
    sys.exit(1 if failing else 0)
