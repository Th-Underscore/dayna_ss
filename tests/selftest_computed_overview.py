"""Hermetic checks for the programmatic overview verification.

An earlier prompt-only fix ("EVIDENCE DISCIPLINE") asked the judge to cite its claims and
got fabricated citations — on s627 it cited turns 5,10,11,13,14,15,16,19 for a claim whose
real turns were 0,1,2,3,4,5,6,8,9,10,11,12,13,14,15,16,18,31. The counts the harness can
compute it must compute. These check the _mechanism_taboo_hits path and its boundary
behaviour, including that it reports nothing rather than inventing a number.
"""

import json
import re
import sys
from pathlib import Path

_here = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_here))
from example_fixtures import example_sheet
import importlib.util

spec = importlib.util.spec_from_file_location('soakmod', _here / "long_horizon_soak.py")
m = importlib.util.module_from_spec(spec)
sys.modules['soakmod'] = m
spec.loader.exec_module(m)

_checks = []


def check(name, ok, detail=""):
    _checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if not ok and detail else ""))


def main():
    spread = json.load(open(example_sheet(), encoding="utf-8"))

    # --- normalize ---
    check("normalize folds em-dash and curly quote",
          m.normalize("Through our LINK — the twin\u2019s vision") == "through our link the twin's vision")
    check("normalize is idempotent", m.normalize(m.normalize("A  B\u2014C")) == m.normalize("A  B\u2014C"))
    check("normalize handles None/empty", m.normalize(None) == "" and m.normalize("") == "")

    # --- vocabulary declared in the spreadsheet, not in code ---
    terms = spread["writing_style"].get("taboo_terms") or []
    check("taboo_terms declared in the spreadsheet", len(terms) >= 10, str(len(terms)))
    check("no hardcoded phrase list inside long_horizon_soak",
          not re.search(r'"through our link"|"twin-vision"',
                        (_here / "long_horizon_soak.py").read_text(encoding="utf-8")))

    # --- the count on real run data ---
    import glob
    from example_fixtures import run_dir

    hist = [["u", open(d + "/reply.txt", encoding="utf-8").read()]
            for d in sorted(glob.glob(str(run_dir("shounen_adventure__b7c4cbc8") / "turn_*")))
            if glob.glob(d + "/reply.txt")]
    check("s627 replies loaded for the fixture", len(hist) == 32, str(len(hist)))
    out = m._mechanism_taboo_hits(spread, hist)
    check("s627 mechanism count is 17 (measured; 18 was my over-matching 'i mirror his stride')",
          out.get("mechanism_named_replies") == 17, json.dumps(out)[:120])
    check("turns list matches the count", len(out.get("turns") or []) == out.get("mechanism_named_replies"))
    check("a reply naming the mechanism is included", 0 in (out.get("turns") or []))
    # turn 2 says "i mirror his stride" — the verb, not the mechanism noun
    check("'i mirror his stride' (verb to reflect a movement) is NOT a hit",
          2 not in (out.get("turns") or []))

    # --- boundary: no vocabulary declared -> no claim ---
    check("undeclared vocabulary returns {} rather than a count",
          m._mechanism_taboo_hits({"writing_style": {"taboos": []}}, hist) == {})
    check("non-str entries in the vocabulary are ignored",
          m._mechanism_taboo_hits({"writing_style": {"taboo_terms": [None, "", "  ", 5]}}, hist) == {})
    check("empty history returns {} rather than 0",
          m._mechanism_taboo_hits(spread, []) == {})

    # --- it attaches to the result under "computed" ---
    res = m._verify_overview_claims({"verdict": "x"}, spread, hist, "(state)")
    check("_verify_overview_claims attaches the computed counts",
          "computed" in res and "mechanism_named_replies" in res["computed"])
    check("the judge's own text is preserved untouched, computed values sit beside it",
          res["verdict"] == "x" and set(res.keys()) == {"verdict", "computed"},
          json.dumps(sorted(res.keys())))
    check("a result with nothing computable is returned unchanged",
          m._verify_overview_claims({"a": 1}, {"writing_style": {}}, [], "") == {"a": 1})

    # --- the old prompt-only mechanism is really gone ---
    src = (_here / "long_horizon_soak.py").read_text(encoding="utf-8")
    check("EVIDENCE DISCIPLINE prompt block is gone", "EVIDENCE DISCIPLINE" not in src)
    check("the evidence response key is gone", '"evidence": [{{' not in src)

    print(f"\n{sum(_checks)}/{len(_checks)} checks passed")
    return 0 if all(_checks) else 1


if __name__ == "__main__":
    sys.exit(main())