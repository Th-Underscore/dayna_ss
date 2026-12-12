"""Replay the memory-claim neutralisation over a run's stored judge records.

Three questions, all answerable from disk without an LLM:
  1. Did the harness-composed memory text replace the judge's?   (COMPOSED vs JUDGE)
  2. Does any stored per-turn summary still carry a decay claim? (SURVIVING CLAIM)
  3. Which judge records exist at all?

The raw judge reply is not persisted anywhere in the run dir, so question 2 tests
the post-fix record directly rather than replaying the pre-fix text.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "benchmarks")
import long_horizon_soak as S

def R0_aggregate(judge_records):
    """Delegate to the harness's own aggregation.

    A mirrored copy would let the two rules drift apart silently, which is the
    failure this whole instrument exists to catch.
    """
    return S._aggregate_memory_usage(judge_records)


COMPOSED = re.compile(r"Retained facts: \d+ in state")


def classify(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return "EMPTY"
    if COMPOSED.search(text):
        return "COMPOSED"
    if re.search(r"\b(lost|loses|decay|decayed|absent|forgotten|partials|no longer"
                 r"|gone by the end|missing)\b", text, re.I):
        return "JUDGE-CLAIM"
    return "JUDGE-PROSE"


def main(run_dir: str):
    root = Path(run_dir)
    if not root.exists():
        print(f"no such run dir: {root}")
        return 1
    print(f"run: {root}")
    print("=" * 78)

    # ---- per-turn summaries.  With summary_raw persisted this becomes provable:
    #     N claims were written and N were removed.
    claims_written = claims_removed = proof_capable = 0
    bad_turns = []
    n = 0
    for rd in sorted(root.glob("turn_*/result.json")):
        d = json.loads(rd.read_text(encoding="utf-8"))
        j = d.get("judge") or {}
        # Classify the STORED text, never a re-stripped copy: re-stripping would
        # hide exactly the surviving claims this check exists to find, because the
        # current stripper would remove them on the spot.
        out = j.get("summary") or ""
        n += 1
        if "summary_raw" in j:
            proof_capable += 1
            if classify(j["summary_raw"]) == "JUDGE-CLAIM":
                claims_written += 1
                if classify(out) != "JUDGE-CLAIM":
                    claims_removed += 1
        c = classify(out)
        # an empty or unclassifiable summary is not a leaked claim
        if c == "JUDGE-CLAIM":
            bad_turns.append((rd.parent.name, out[:90]))
    print(f"per-turn judge records: {n}")
    print(f"  with a persisted raw summary : {proof_capable}"
          f"{'' if proof_capable else '  <- run predates summary_raw capture'}")
    print(f"  memory claims the model wrote: {claims_written}")
    print(f"  of those, removed by the strip: {claims_removed}")
    print(f"  summaries still carrying a claim: {len(bad_turns)}")
    for t, ex in bad_turns[:6]:
        print(f"    {t}: {ex}")
    print()

    # ---- rolling overviews: the text that must now be composed
    print("rolling overviews:")
    composed = judge_auth = raw_captured = 0
    for ov in sorted(root.glob("rolling_overview_*.json")):
        d = json.loads(ov.read_text(encoding="utf-8"))
        c = classify(d.get("memory_fidelity"))
        if c == "COMPOSED":
            composed += 1
        elif c == "JUDGE-CLAIM":
            judge_auth += 1
        raw = d.get("memory_fidelity_raw")
        # Verdicts accumulate across judged turns; the buckets describe current
        # state, so the aggregate must come from the newest turn only. This
        # reports whether that aggregation actually reached the stored text.
        agg = R0_aggregate(d.get("judge_records") or [])
        agg_ok = isinstance(agg, dict) and bool(agg.get("memory_usage_basis", {}).get("verdicts"))
        composed_live = "Retained facts:" in (d.get("memory_fidelity") or "")
        # both halves must hold: the judge records carried the verdicts AND the
        # stored sentence is the composed one, not the no-measurement fallback
        reached = composed_live and agg_ok
        if isinstance(raw, str) and raw.strip():
            raw_captured += 1
            print(f"  {ov.name:26s} stored={c:12s} model-wrote={classify(raw)}")
        else:
            print(f"  {ov.name:26s} {c}")
        print(f"      aggregation reached the sentence: {reached}")
    print(f"  -> composed: {composed}   judge-authored-with-claims: {judge_auth}"
          f"   model text preserved: {raw_captured}")
    print()

    # ---- memory_usage presence, the judge's scored channel
    mu = miss = rejected = usable = 0
    for ov in sorted(root.glob("rolling_overview_*.json")):
        d = json.loads(ov.read_text(encoding="utf-8"))
        if "memory_usage" in d:
            mu += 1
    for rd in sorted(root.glob("turn_*/result.json")):
        j = (json.loads(rd.read_text(encoding="utf-8")).get("judge") or {})
        m = j.get("memory_usage")
        if isinstance(m, dict):
            usable += 1
            b = m.get("memory_usage_basis") or {}
            miss += int(b.get("verdicts", {}).get("missed", 0) or 0)
        for ch in (j.get("memory_usage_checks") or []):
            if isinstance(ch, dict) and ch.get("verdict") == "missed":
                miss += 1
        rejected += len(j.get("memory_usage_rejected") or [])
    print(f"overviews carrying memory_usage: {mu}")
    print(f"judged turns with a memory_usage measurement: {usable}")
    print(f"cards judged 'missed' across all turns: {miss}")
    print(f"answers rejected outside the closed vocabulary: {rejected}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else
                  "runs/shounen_adventure__67654f94"))