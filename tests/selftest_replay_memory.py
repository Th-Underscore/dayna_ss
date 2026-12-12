"""Hermetic checks for benchmarks/replay_memory_claims.py.

Builds synthetic run dirs in a temp directory and asserts the instrument's
counts, including that it reports honestly when a run predates the raw-capture
change rather than silently claiming zero.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "benchmarks")
import replay_memory_claims as R

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))


def make_run(tmp: Path, turns: list[dict], overviews: list[dict]) -> Path:
    d = tmp / "shounen_adventure__hermetic"
    d.mkdir(parents=True, exist_ok=True)
    for i, judge in enumerate(turns):
        td = d / f"turn_{i:03d}"
        td.mkdir(exist_ok=True)
        (td / "result.json").write_text(
            json.dumps({"turn": i, "judge": judge}, indent=1), encoding="utf-8")
    for i, ov in enumerate(overviews):
        (d / f"rolling_overview_{i * 8 + 8:03d}.json").write_text(
            json.dumps(ov, indent=1), encoding="utf-8")
    return d


def capture(run: Path) -> str:
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.main(str(run))
    return buf.getvalue()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ---- 1. a run predating summary_raw must SAY so, not report zero claims
        old = make_run(tmp / "a", [{"summary": "Craft sentence only."}], [])
        out = capture(old)
        check("predates-capture run reports that honestly",
              "predates summary_raw capture" in out)
        check("no claims are asserted for a predates-capture run",
              "memory claims the model wrote: 0" in out)

        # ---- 2. a claim that was written AND removed is counted as removed
        r_new = make_run(tmp / "b", [{
            "summary": "The beat advances cleanly.",
            "summary_raw": "The beat advances cleanly. It loses Lowe's red thread entirely.",
        }], [])
        out = capture(r_new)
        check("raw capture is detected", "with a persisted raw summary : 1" in out)
        check("the written claim is counted", "memory claims the model wrote: 1" in out)
        check("the removal is counted", "of those, removed by the strip: 1" in out)
        check("nothing survives", "summaries still carrying a claim: 0" in out)

        # ---- 3. a claim that survives (pre-widened-strip output) IS reported
        r_leak = make_run(tmp / "c", [{
            "summary": "It loses Lowe's red thread entirely.",
        }], [])
        out = capture(r_leak)
        check("a surviving claim is named in the output",
              "summaries still carrying a claim: 1" in out)

        # ---- 4. judge-authored overview text vs composed text
        r_ov = make_run(tmp / "d", [], [
            {"memory_fidelity": "The final state retains the twins but loses the ring-glass."},
        ])
        out = capture(r_ov)
        check("judge-authored claim is classified",
              "judge-authored-with-claims: 1" in out)

        r_comp = make_run(tmp / "e", [], [
            {"memory_fidelity": "Retained facts: 4 in state, 1 named or paraphrased."},
        ])
        out = capture(r_comp)
        check("composed text is classified", "composed: 1" in out)
        check("composed text is not counted as a judge claim",
              "judge-authored-with-claims: 0" in out)

        # ---- 5. the raw model text is preserved beside a composed one
        r_both = make_run(tmp / "f", [], [
            {"memory_fidelity": "Retained facts: 4 in state, 1 named or paraphrased.",
             "memory_fidelity_raw": "The final state retains the twins but loses the ring-glass."},
        ])
        out = capture(r_both)
        check("both versions are shown side by side",
              "model-wrote=JUDGE-CLAIM" in out and "stored=COMPOSED" in out)

        # ---- 6. nested memory_usage shape is read, and rejected answers counted
        r_use = make_run(tmp / "g", [{
            "memory_usage": {"memory_usage": 1.0,
                             "memory_usage_basis": {"verdicts": {"missed": 2}}},
            "memory_usage_checks": [{"verdict": "missed", "fact": "x"}],
            "memory_usage_rejected": [{"verdict": "decayed"}],
        }], [{"memory_usage": 1.0}])
        out = capture(r_use)
        check("a measured turn is counted",
              "judged turns with a memory_usage measurement: 1" in out)
        check("missed cards are counted", "cards judged 'missed' across all turns: 3" in out)
        check("rejected answers are counted",
              "answers rejected outside the closed vocabulary: 1" in out)

        # ---- 7. an empty run does not crash
        empty = tmp / "h"
        empty.mkdir()
        try:
            out = capture(empty)
            check("an empty run is handled", "per-turn judge records: 0" in out or
                  "no such run dir" in out)
        except Exception as e:
            check("an empty run is handled", False, str(e))

        # ---- 8. an empty/None summary is not a leaked claim
        r_none = make_run(tmp / "i", [{"summary": None}, {"summary": ""}, {}], [])
        out = capture(r_none)
        check("records without a summary are not counted as claims",
              "summaries still carrying a claim: 0" in out)
        check("they are still counted as judge records",
              "per-turn judge records: 3" in out)

        # ---- 9. the aggregation check reports a pre-fix overview honestly
        r_pre = make_run(tmp / "j", [], [{
            "judge_records": [{"turn": 4, "memory_usage": {
                "memory_usage_basis": {"verdicts": {"used": 2}}}}],
            "memory_fidelity":
                "Memory: no card-based usage measurement for this turn."}])
        out = capture(r_pre)
        check("a pre-fix overview is reported as not carrying the aggregation",
              "aggregation reached the sentence: False" in out)

        r_post = make_run(tmp / "k", [], [{
            "judge_records": [{"turn": 4, "memory_usage": {
                "memory_usage_basis": {"verdicts": {"used": 2}}}}],
            "memory_fidelity": "Retained facts: 2 in state, 1 named or paraphrased."}])
        out = capture(r_post)
        check("a post-fix overview is reported as carrying it",
              "aggregation reached the sentence: True" in out)

        # ---- 10. the aggregate mirrors production: buckets from the latest
        # turn only, verdicts summed
        agg = R.R0_aggregate([
            {"memory_usage": {"memory_usage_basis": {"verdicts": {"used": 1}},
                              "memory_retention_buckets": {"retention_ok": 3}}},
            {"memory_usage": {"memory_usage_basis": {"verdicts": {"used": 4}},
                              "memory_retention_buckets": {"retention_ok": 9}}},
        ])
        check("verdicts sum across turns",
              agg["memory_usage_basis"]["verdicts"]["used"] == 5)
        check("buckets come from the latest turn, not the sum",
              agg["memory_retention_buckets"]["retention_ok"] == 9)

    n = sum(1 for _, ok, _ in CHECKS if ok)
    for name, ok, detail in CHECKS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    print(f"\n{n}/{len(CHECKS)} checks passed")
    return 0 if n == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())