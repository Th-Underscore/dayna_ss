#!/usr/bin/env python3
"""Hermetic check of the unused-detail judge check.

Renders the real judge prompt (against the production spreadsheet) in both
shapes — names provided and not — and asserts the block, section, and response
key appear only when they should; then exercises the deterministic column's
matching and the verdict-fold counts.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
spec = importlib.util.spec_from_file_location("soak", ROOT / "benchmarks" / "long_horizon_soak.py")
soak = importlib.util.module_from_spec(spec)
sys.argv = ["selftest"]
try:
    spec.loader.exec_module(soak)
except SystemExit:
    pass

failures = []

# ---- prompt rendering, both shapes -----------------------------------------
sheet = json.loads((ROOT / "benchmarks" / "spreadsheets" / "shounen_twins.json").read_text(encoding="utf-8"))
msgs = soak.build_judge_messages(sheet, [], [], [["u", "r"]], "STATE", "the reply",
                                 memory_key={}, unused_detail_names=None)
sysmsg = msgs[0]["content"]
if "NAMES AVAILABLE THIS TURN BUT NOT NAMED" in sysmsg:
    failures.append("empty name list still rendered a names block")
if "D. UNUSED DETAIL CHECK" not in sysmsg:
    failures.append("section D missing from the judge prompt")
if "unused_detail_checks" not in sysmsg:
    failures.append("response skeleton lacks unused_detail_checks")

names = ["ember-stone", "red-thread cuffs", "The Examiner"]
msgs = soak.build_judge_messages(sheet, [], [], [["u", "r"]], "STATE", "the reply",
                                 memory_key={}, unused_detail_names=names)
sysmsg = msgs[0]["content"]
for n in names:
    if n not in sysmsg:
        failures.append(f"name {n!r} not handed to the judge")
if "unused_detail_checks" not in sysmsg:
    failures.append("response skeleton lost unused_detail_checks when names were given")

# ---- deterministic column: matching + guards --------------------------------
class _Ctx:
    relevant_entities = {"characters": {"Kira": 80.0}, "elements": {"ember-stone": 75.0, "ring-glass": 60.0}}


cu = soak._measure_context_use(_Ctx(), "The grey stone is cold in my hand.")
expected_unused = {"Kira", "ring-glass"}
if not cu or cu["used"] != 1 or cu["available"] != 3:
    failures.append(f"matching wrong: {cu and (cu['used'], cu['available'])}")
elif set(cu["names_unused"]) != expected_unused:
    failures.append(f"unused set wrong: {cu['names_unused']}")

# self-exclusion: a first-person reply cannot name its own writer (s622 smoke
# found Kira "unused" on every turn, polluting both the rate and the judge list)
cu2 = soak._measure_context_use(_Ctx(), "The grey stone is cold in my hand.",
                                self_parts={"kira"})
if not cu2 or cu2["available"] != 2 or set(cu2["names_unused"]) != {"ring-glass"}:
    failures.append(f"self-exclusion wrong: {cu2 and (cu2['available'], cu2['names_unused'])}")
if soak._name_parts("Kira Hakari") != {"kira", "hakari"}:
    failures.append(f"_name_parts wrong: {soak._name_parts('Kira Hakari')}")
if soak._measure_context_use(None, "x") is not None:
    failures.append("None context should return None")
if soak._measure_context_use(_Ctx(), "") is not None:
    failures.append("empty reply should return None")

# ---- verdict fold -----------------------------------------------------------
verdicts = [
    {"name": "a", "verdict": "missed"},
    {"name": "b", "verdict": "used_in_paraphrase", "reply_quote": "the stitched bindings"},
    {"name": "c", "verdict": "appropriately_omitted"},
]
counts = {}
for c in verdicts:
    counts[c.get("verdict")] = counts.get(c.get("verdict"), 0) + 1
if counts != {"missed": 1, "used_in_paraphrase": 1, "appropriately_omitted": 1}:
    failures.append(f"verdict counts wrong: {counts}")

if failures:
    print("FAILED:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ALL PASSED: unused-detail judge check (prompt shapes, matching, verdict fold)")