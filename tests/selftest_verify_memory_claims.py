"""Hermetic checks for benchmarks/verify_memory_claims.py.

Builds a synthetic run (manifest + one state snapshot + a Tier 1 ledger) and
asserts each verdict shape, including the two that matter most: the only shape
that supports a 'decay' narrative, and the artifact-exclusion that keeps schema
prose from fabricating state.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import verify_memory_claims as V

CHECKS: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))


SHEET = {
    "name": "synthetic",
    "notes": [
        {"id": "n01", "plant_turn": 1, "needle": "ember-stone",
         "synonyms": ["cracked stone"], "expect": {"contains": "ember-stone"}},
        {"id": "n02", "plant_turn": 2, "needle": "ring-glass",
         "synonyms": ["grey glass"], "expect": {"contains": "ring-glass"}},
        {"id": "n03", "plant_turn": 3, "needle": "red thread",
         "synonyms": [], "expect": {"contains": "red thread"}},
        {"id": "n04", "plant_turn": 90, "needle": "hearth-keeper seal",
         "synonyms": [], "expect": {"contains": "late-seal"}},
    ],
}


def build_run(tmp: Path, ledger_notes: dict, state_files: dict) -> Path:
    run = tmp / "run__abc"
    (run / "turn_009" / "state_snapshot").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"spreadsheet": "synthetic"}), encoding="utf-8")
    for name, text in state_files.items():
        (run / "turn_009" / "state_snapshot" / name).write_text(text, encoding="utf-8")
    (run / "note_ledger.json").write_text(json.dumps({"notes": ledger_notes}), encoding="utf-8")
    # the sheet is resolved by stem from benchmarks/spreadsheets; point it at a
    # temp copy so the test never touches real data
    spr = tmp / "spreadsheets"
    spr.mkdir(exist_ok=True)
    (spr / "synthetic.json").write_text(json.dumps(SHEET), encoding="utf-8")
    return run


def with_cwd(directory: Path):
    import os
    prev = Path.cwd()
    os.chdir(directory)
    return prev


def main():
    import os

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ledger = {
            "n01": {"id": "n01", "classification": "reached_state_and_prose",
                    "in_state": [2, 3, 9], "in_prose": [3], "planted_turn": 1},
            "n02": {"id": "n02", "classification": "write_side_gap",
                    "in_state": [], "in_prose": [1], "planted_turn": 1},
            "n03": {"id": "n03", "classification": "state_retained_narration_ceased",
                    "in_state": [0, 1, 9], "in_prose": [], "planted_turn": 2},
            "n04": {"id": "n04", "classification": "never_introduced",
                    "in_state": [], "in_prose": [], "planted_turn": None},
        }
        files = {
            "characters.json": '{"entries": {"Soren": {"description": "clutching an ember-stone"}}}',
            "events.json": '{"entries": {"sc1": {"summary": "the lamp flares once and dies"}}}',
            # engine artifacts: a sample entity name that is also a note needle
            "subjects_schema.json": '{"hint": "sample title e.g. \\"Ring-Glass\\" never a crowd"}',
            "format_templates.json": '{"t": "ember-stone appears in a template example"}',
        }
        prev = with_cwd(tmp)
        try:
            run = build_run(tmp, ledger, files)
            r = V.verify(run)

            check("verdict keys cover every claim label",
                  set(r["items"]) == set(V.CLAIM_KEYS))
            rec = {x["id"]: x for x in r["items"]["ember-stone"]}
            check("a note in state and present in files is confirmed_present",
                  rec["n01"]["verdict"] == "confirmed_present", str(rec["n01"].get("verdict")))
            check("confirmed_present carries the matching own term",
                  rec["n01"].get("own_terms_hit") == ["ember-stone"], str(rec["n01"].get("own_terms_hit")))
            check("confirmed_present carries a real state quote",
                  "characters.json" in (rec["n01"].get("quote") or ""), str(rec["n01"].get("quote")))

            rg = {x["id"]: x for x in r["items"]["ring-glass"]}["n02"]
            check("schema-only hits do not count as state",
                  rg["verdict"] == "confirmed_absent", str(rg.get("verdict")))
            check("a note absent from state is not marked present",
                  rg.get("present") is False)
            check("artifact exclusion keeps quotes out of engine files",
                  "subjects_schema" not in (rg.get("quote") or ""), str(rg.get("quote")))

            rt = {x["id"]: x for x in r["items"]["red thread"]}["n03"]
            check("in_state non-empty with no file hit is in_state_then_left",
                  rt["verdict"] == "in_state_then_left", str(rt.get("verdict")))
            check("in_state_then_left is the only decay-supported shape",
                  V.decay_supported(rt) is True)

            n01 = {x["id"]: x for x in r["items"]["ember-stone"]}["n01"]
            check("a currently-present note is never decay-supported",
                  V.decay_supported(n01) is False)
            check("an absent-due-to-write-gap note is not decay-supported",
                  V.decay_supported(rg) is False)

            ls = {x["id"]: x for x in r["items"]["seal-rigging"]}.get("n04")
            check("a note whose plant turn is beyond the run is planted_for_later",
                  ls is not None and ls["verdict"] == "planted_for_later", str(ls and ls.get("verdict")))

            # no declared note carries the claim -> literal state fallback
            check("a claim with no declared note falls back to the state files",
                  r["items"]["unlit"][0]["verdict"] in
                  ("present_in_state_no_note", "absent_in_state_no_note"),
                  str(r["items"]["unlit"][0].get("verdict")))
            check("a claim nowhere in state is reported absent, not silently dropped",
                  r["items"]["blink"][0]["verdict"] == "absent_in_state_no_note")

            # a stem-only hit is flagged, never treated as the note's evidence
            wick = {x["id"]: x for x in r["items"]["wick"]}.get("n08")
            if wick:
                check("stem-only hits are reported separately from own terms",
                      "stem_only_hits" in wick or wick["verdict"] == "confirmed_absent",
                      str(wick.get("stem_only_hits")))

            # a ledger with no entry for a declared note is unresolved, not absent
            partial = dict(ledger)
            partial.pop("n01")
            (run / "note_ledger.json").write_text(json.dumps({"notes": partial}), encoding="utf-8")
            r2 = V.verify(run)
            miss = {x["id"]: x for x in r2["items"]["ember-stone"]}["n01"]
            check("a declared note missing from the ledger is unresolved",
                  miss["verdict"] == "unresolved", str(miss.get("verdict")))
        finally:
            os.chdir(prev)

    for name, ok, detail in CHECKS:
        print(("PASS  " if ok else "FAIL  ") + name + ((" | " + detail) if detail and not ok else ""))
    bad = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS)-len(bad)}/{len(CHECKS)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()