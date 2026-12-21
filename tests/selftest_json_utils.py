"""Hermetic checks for load_json's missing-vs-corrupt contract.

A missing file is an expected state and yields {}; a corrupt file is a bug and
must raise (naming the file) rather than silently yielding {} and letting the
caller wipe the subject.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.json_utils import load_json  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)

    check(load_json(d / "absent.json") == {}, "missing file yields {}")

    good = d / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    check(load_json(good) == {"a": 1}, "valid file loads")

    bad = d / "bad.json"
    bad.write_text('{"a": 1', encoding="utf-8")
    try:
        load_json(bad)
        check(False, "corrupt file raises")
    except json.JSONDecodeError as e:
        check(bad.name in str(e), "corrupt file raises and names the file")

    empty = d / "empty.json"
    empty.write_text("", encoding="utf-8")
    try:
        load_json(empty)
        check(False, "empty file raises")
    except json.JSONDecodeError:
        check(True, "empty file raises")

passed = sum(ok for ok, _ in checks)
for ok, msg in checks:
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
