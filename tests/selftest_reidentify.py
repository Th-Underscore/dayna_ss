"""Hermetic test for the pre-mint reidentify gate (no LLM, no GPU).

Covers the three things that can silently corrupt state: the collision signal
(which proposals reach the gate), the merge execution (rekey, alias retention,
pointer rewrite), and the paths that must be left alone (underscore keys,
free-text relationship keys, entry ordering, list branches).
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_checks = []


def check(name, ok, detail=""):
    _checks.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail and not ok else ""))


def load_helpers():
    src = (ROOT / "agents/data_summarizer/parsing.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    want = {"_name_tokens", "_reidentify_candidates", "_rewrite_entity_references"}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    if {f.name for f in fns} != want:
        raise SystemExit(f"parsing.py is missing helpers: {want - {f.name for f in fns}}")
    ns = {"re": re, "Any": object}
    body: list = list(fns)
    exec(compile(ast.Module(body=body, type_ignores=[]), "<reidentify-helpers>", "exec"), ns)
    return ns["_reidentify_candidates"], ns["_rewrite_entity_references"]


def main():
    candidates, rewrite = load_helpers()

    store = {
        "Master Orrel Vance": {"importance": {"score": 40}},
        "Kira Hakari": {},
        "The Examiner": {},
        "Academy guards": {},
    }

    # --- collision signal -------------------------------------------------
    cases = [
        ("Master Vance", ["Master Orrel Vance"], "measured s623 residue: non-contiguous split"),
        ("Orrel Vance", ["Master Orrel Vance"], "prefix dropped"),
        ("Kira Hakari", [], "identical name is the dedupe's job, not the gate's"),
        ("Soren Hakari", [], "shared surname only, neither side is a subset"),
        ("Academy", ["Academy guards"], "single shared token, subset relation"),
        ("The Examiner", [], "unrelated"),
    ]
    for name, expected, why in cases:
        got = candidates(store, name)
        check(f"candidates({name!r})", got == expected, f"got {got}, expected {expected} ({why})")

    crowded = {f"Master {w} Vance": {} for w in ("Orrel", "Jorrel", "Dorrel")}
    check("candidates capped, so one mint costs at most a bounded gate", len(candidates(crowded, "Master Vance")) == 2)

    # --- merge execution -------------------------------------------------
    data = {
        "characters": {
            "_counter": 7,
            "Master Orrel Vance": {
                "aliases": ["Orrel"],
                "description": "Academy examiner",
                "knows": {"ember_stone": "knows"},
                "group_status": {"Halcyon Forge Academy": {"position": ["Examiner"]}},
            },
            "Kira Hakari": {"aliases": []},
        },
        "groups": {"_counter": 3, "Halcyon Forge Academy": {"characters": {"Master Orrel Vance": {"position": "Examiner"}}}},
        "elements": {"chalk slate": {"events": ["Initial Gathering at the Ashen Gate"], "relationships": {"applicants": {}}}},
    }

    n = rewrite(data, "Master Orrel Vance", "Master Vance")
    check("rekey + pointer rewrite both happen", n == 2, f"got {n} rewrites")
    check("entry re-keyed", "Master Vance" in data["characters"])
    check("old key gone", "Master Orrel Vance" not in data["characters"])
    check("cross-subject pointer rewritten", list(data["groups"]["Halcyon Forge Academy"]["characters"]) == ["Master Vance"])
    check("nested dict fields preserved", data["characters"]["Master Vance"]["knows"] == {"ember_stone": "knows"})
    check("group_status value preserved", data["characters"]["Master Vance"]["group_status"]["Halcyon Forge Academy"]["position"] == ["Examiner"])
    check("underscore keys untouched", data["characters"]["_counter"] == 7 and data["groups"]["_counter"] == 3)
    check("free-text relationship key untouched", list(data["elements"]["chalk slate"]["relationships"]) == ["applicants"])
    check("event title list item untouched", data["elements"]["chalk slate"]["events"] == ["Initial Gathering at the Ashen Gate"])
    check("neighbour entry untouched", data["characters"]["Kira Hakari"] == {"aliases": []})

    # ordering must survive a rekey (archival reads the most recent entry)
    ordered = {f"e{i}": {} for i in range(5)}
    rewrite(ordered, "e2", "renamed")
    check("entry ordering preserved by rekey", list(ordered) == ["e0", "e1", "renamed", "e3", "e4"], str(list(ordered)))

    # no-op and degenerate inputs
    before = repr(data["characters"])
    check("same-name rewrite is a no-op", rewrite(data, "Master Vance", "Master Vance") == 0 and repr(data["characters"]) == before)
    check("empty name rewrite is a no-op", rewrite(data, "", "x") == 0)
    check("missing name rewrite is a no-op", rewrite(data, "Nobody", "x") == 0)
    check("non-dict store returns no candidates", candidates([], "Master Vance") == [])
    check("empty proposed name returns no candidates", candidates(store, "") == [])

    # the gate's contract: a response the model must be able to produce
    from_reidentify = (ROOT / "agents/data_summarizer/reidentify.py").read_text(encoding="utf-8")
    check("gate normalizes its response", "_canonical_name_from(strip_response(response))" in from_reidentify)
    check("gate treats NO as 'mint normally'", "_is_negative_verdict(canonical)" in from_reidentify)
    check("serial-only guard present", 'max_subject_workers' in from_reidentify)

    # a verbose or quoted answer must never become a dict key
    tree2 = ast.parse(from_reidentify)
    body = [n for n in tree2.body if isinstance(n, ast.FunctionDef) and n.name == "_canonical_name_from"]
    check("canonical-name reducer exists in reidentify.py", len(body) == 1)
    if body:
        ns2: dict = {"CANONICAL_NAME_MAX_CHARS": 64}
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "<r>", "exec"), ns2)
        canon = ns2["_canonical_name_from"]
        for text, want in [
            ('"Master Orrel Vance"', "Master Orrel Vance"),
            ("Master Orrel Vance.", "Master Orrel Vance"),
            ("  Master   Orrel Vance \n", "Master Orrel Vance"),
            ("NO", "NO"),
            ("", ""),
            ("These are clearly two different characters because one is an examiner and the other an "
             "applicant, and their descriptions diverge on several points of detail.", ""),
        ]:
            check(f"canonical from {text[:24]!r}", canon(text) == want, f"got {canon(text)!r}")

    failed = [name for name, ok, _ in _checks if not ok]
    print(f"\n{len(_checks) - len(failed)}/{len(_checks)} checks passed")
    if failed:
        print("FAILED:", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())