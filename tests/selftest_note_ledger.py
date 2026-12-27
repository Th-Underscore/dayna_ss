"""Hermetic checks for the Tier-1 note ledger.

Two layers: pure-logic cases (no run data) and a recorded-run replay that must
reproduce the hand-checked failure sites from shounen_adventure__9f35ce03.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import note_ledger as L  # noqa: E402
from example_fixtures import example_sheet, run_dir  # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))


# ---------------------------------------------------------------- pure logic
def test_norm():
    check("norm folds curly quotes and dashes",
          L.norm("He said \u2018hi\u2019\u2014then left") == "he said 'hi'-then left")
    check("norm collapses whitespace", L.norm("a  b\n\nc") == "a b c")
    check("norm is non-string safe", L.norm(None) == "" and L.norm(12) == "")
    check("norm is idempotent",
          L.norm(L.norm("x \u2014 y")) == L.norm("x \u2014 y"))


def test_int():
    check("_int passes ints", L._int(7) == 7)
    check("_int reads plant wrappers", L._int({"turn": 12}) == 12)
    check("_int reads recall wrappers", L._int({"due": 99}) == 99)
    for bad in (None, "abc", [], {}, True):
        check(f"_int rejects {bad!r}", L._int(bad) is None)


def test_terms():
    note = {"needle": "Ember-Stone", "needle_syns": ["cracked stone", "", None, 5]}
    t = L.note_terms(note)
    check("terms folds the needle and drops blanks/non-strings",
          t == ["ember-stone", "cracked stone"], str(t))
    check("terms is empty with no needle", L.note_terms({}) == [])


def test_classify():
    m = {"id": "x"}
    cases = [
        ([1], [2], [3], "reached_state_and_prose"),
        ([1], [], [], "write_side_gap"),
        ([], [2], [], "state_retained_narration_ceased"),
        ([], [], [], "never_introduced"),
        ([5], [], [], "write_side_gap"),          # empty lists are falsy, not None
        ([], [], [], "offered_but_never_echoed", [9]),   # guide wrote it, writer did not
        ([1], [1], [], "reached_state_and_prose"),      # input presence is irrelevant
        ([], [], [], "never_introduced", None),        # no input at all -> not echo-caused
    ]
    for case in cases:
        pr, st, cx, want = case[0], case[1], case[2], case[3]
        ip = case[4] if len(case) > 4 else None
        check(f"classify prose={pr} state={st} input={ip} -> {want}",
              L.classify(m, pr, st, cx, ip) == want)
    # a note whose prose stopped but state persists must NOT read as decay
    check("narration ceasing does not collapse to a single bucket",
          L.classify(m, [1, 2], [1, 2, 3, 4, 5], []) == "reached_state_and_prose")


def test_summarize():
    led = {
        "a": {"classification": "reached_state_and_prose", "planted_turn": 0},
        "b": {"classification": "write_side_gap", "planted_turn": 2},
        "c": {"classification": "never_introduced", "planted_turn": None},
    }
    s = L.summarize(led)
    check("summarize counts all notes", s["notes_total"] == 3)
    check("summarize counts planted only", s["notes_planted"] == 2)
    check("summarize splits planted classifications",
          s["planted_classifications"]["write_side_gap"] == 1
          and s["classifications"]["never_introduced"] == 1)


# ------------------------------------------------------- recorded-run replay
def test_recorded_run():
    run = run_dir("shounen_adventure__9f35ce03")
    sheet = example_sheet()
    if not (run.exists() and (run / "turn_085").exists() and sheet.exists()):
        print("skip: recorded-run replay needs the full 86-turn run")
        return
    spreadsheet = json.load(open(sheet, encoding="utf-8"))
    led = L.scan(run, spreadsheet)

    # the hand-checked numbers from the same run, transcribed
    # Hand-checked against shounen_adventure__9f35ce03, using each note's FULL
    # declared term set (needle + needle_syns). The narrower ad-hoc probes used
    # during manual triage found fewer turns -- n88 read as a write-side gap only
    # because 'vertigo' is a synonym the note declares but the probe missed.
    expect = {
        "n87": ("offered_but_never_echoed", 8, []),
        "n88": ("offered_but_never_echoed", 32, []),
        "n12": ("reached_state_and_prose", 27, [27, 28, 31, 32, 38, 40, 41, 42]),
        "n09": ("reached_state_and_prose", 2, None),
        "n01": ("reached_state_and_prose", 0, None),
    }
    for nid, (cls, plant, prose) in expect.items():
        if nid not in led:
            check(f"{nid} present in the ledger", False, "missing")
            continue
        r = led[nid]
        check(f"{nid} classifies as {cls}", r["classification"] == cls,
              f"got {r['classification']}")
        if plant is not None:
            check(f"{nid} planted at turn {plant}", r["planted_turn"] == plant,
                  f"got {r['planted_turn']}")
        if prose is not None:
            got = r["in_prose"]
            check(f"{nid} prose turns == {prose}", got == prose, f"got {got}")

    # n12 is the axis the old scorer conflated: state must run far past prose
    n12 = led["n12"]
    check("n12 state outlives prose (narration ceased, not decay)",
          n12["in_state"] and n12["in_state"][-1] > n12["in_prose"][-1],
          f"state to {n12['in_state'][-1] if n12['in_state'] else '-'}"
          f" / prose to {n12['in_prose'][-1] if n12['in_prose'] else '-'}")
    # n88: never in prose nor state -- same class as n87, NOT the write-side gap
    # the manual triage's narrower probe suggested
    n88 = led["n88"]
    check("n88 never enters prose (write-side-gap claim was a probe artifact)",
          not n88["in_prose"] and not n88["in_state"])
    check("n87 and n88 share a failure class (writer never echoed)",
          led["n87"]["classification"] == led["n88"]["classification"]
          == "offered_but_never_echoed")
    check("n87/n88 were present in the guide's turns (echo, not absence)",
          bool(led["n87"]["in_input"]) and bool(led["n88"]["in_input"]))
    check("n48 is the single genuine write-side gap",
          led["n48"]["classification"] == "write_side_gap"
          and len(led["n48"]["in_prose"]) == 3 and not led["n48"]["in_state"])
    check("planted notes mostly land (>= 12 of 22 fully retained)",
          sum(1 for r in led.values() if r["planted_turn"] is not None
              and r["classification"] == "reached_state_and_prose") >= 12)
    # the ledger must not lose notes the sweep found
    s = L.summarize(led)
    check("all 94 spreadsheet notes are scanned", s["notes_total"] == 94,
          str(s["notes_total"]))
    check("planted count matches the reconstructed set (22)", s["notes_planted"] == 22,
          str(s["notes_planted"]))


def test_write_ledger():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nested" / "ledger.json"
        led = {"a": {"classification": "never_introduced", "planted_turn": None}}
        L.write_ledger(p, led, 12, {"n01", "n02"})
        d = json.load(open(p, encoding="utf-8"))
        check("ledger writes turn, offered, notes, summary",
              d["turn"] == 12 and d["offered"] == ["n01", "n02"]
              and "summary" in d and "notes" in d)
        check("ledger write is atomic (no .tmp left behind)",
              not (Path(td) / "nested" / "ledger.tmp").exists())
        check("ledger overwrites in place",
              L.write_ledger(p, led, 13, set()) is None
              and json.load(open(p, encoding="utf-8"))["turn"] == 13)


def main():
    for fn in (test_norm, test_int, test_terms, test_classify,
               test_summarize, test_recorded_run, test_write_ledger):
        fn()
    for name, ok, detail in CHECKS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    bad = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS)-len(bad)}/{len(CHECKS)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())