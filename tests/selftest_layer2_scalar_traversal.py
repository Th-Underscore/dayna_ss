"""Layer-2 scalar-traversal guard in _validate_branch_updates.

recursive_get returns None the moment ANY ancestor is a scalar, so the
original immediate-parent existence check could not distinguish "parent
missing" from "parent blocked by a scalar deeper up the chain" -- it took
the create branch and crashed inside recursive_set with
"'str' object does not support item assignment".
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT.parent.parent, ROOT.parent):
    sys.path.insert(0, str(p))

from dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402

failures = []


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond:
        failures.append(label)


ds = DataSummarizer.__new__(DataSummarizer)


def validate(data, path, value="v"):
    return ds._validate_branch_updates("elements", data, json.dumps([{"path": path, "value": value}]), None)


def expect_reject(data, path):
    try:
        valid, errors = validate(data, path)
    except Exception as e:  # noqa: BLE001
        check(False, f"{path}: raised {type(e).__name__}: {e}")
        return
    check(not valid and any("scalar" in e for e in errors),
          f"{path}: rejected as scalar traversal, got valid={valid} errs={errors}")


def expect_accept(data, path, value="v"):
    try:
        valid, errors = validate(data, path, value)
    except Exception as e:  # noqa: BLE001
        check(False, f"{path}: raised {type(e).__name__}: {e}")
        return
    check(bool(valid) and not errors, f"{path}: accepted, got valid={valid} errs={errors}")


# The live s117 defect: a 4-deep path descending through a dict[str, str] value.
expect_reject({"events": {"first_candle": "the candle guttered"}}, "events.first_candle.description.0")
# Same shape in the legacy list[str] layout.
expect_reject({"events": ["the candle guttered"]}, "events.0.description.0")
# None is scalar for traversal purposes too.
expect_reject({"events": None}, "events.a.b")
# Pre-existing immediate-parent case must stay rejected.
expect_reject({"events": {"first_candle": "x"}}, "events.first_candle.description")
# Keyed chronicle: replacing an existing facet is the normal, intended write.
expect_accept({"events": {"first_candle": "old"}}, "events.first_candle", "new")
# Keyed chronicle: minting a new facet is legitimate.
expect_accept({"events": {}}, "events.new_facet")
# Missing intermediates still get created rather than rejected.
expect_accept({"events": {}}, "events.new_facet.description")

print(f"\n{'ALL PASSED' if not failures else 'FAILURES: ' + str(len(failures))}"
      f" ({len(failures) + 7 - len(failures)}/7 checks)")
sys.exit(1 if failures else 0)