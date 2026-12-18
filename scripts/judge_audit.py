#!/usr/bin/env python3
"""Judge attribution audit: are memory_fidelity verdicts pointing at the right gap?

For every judge fact-check in a run, re-derives presence from ground truth:
  state    = the DSS state snapshot at that turn (did DSS absorb it?)
  context  = the writer's rendered context at that turn (was it retrievable?)
  reply    = that turn's prose (did the writer use it?)
and cross-tabulates against the judge's own verdict (retained/partial/missing)
plus the state_quote it claimed.

The decisive cells:
  - verdict missing/partial AND in_state   -> the gap is writer echo (judge correct to
    call it missing from the REPLY, but memory_fidelity is not measuring DSS memory)
  - verdict missing/partial AND NOT in_state AND in_context -> retrieval gap
  - verdict missing/partial AND NOT in either -> true write-side gap
  - verdict retained AND state_quote absent from state -> judge inaccuracy
"""
import argparse
import json
import re
import sys
from collections import Counter
from run_paths import RUNS_ROOT, resolve_run
from pathlib import Path

STOP = set("""the a an and or of to in on at by for with from as is are was were be been being it its
this that these those has have had do does did not no his her their our your my we you they he she i
""".split())


def tokens(s: str) -> list[str]:
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return [t for t in s.split() if len(t) > 3 and t not in STOP]


def presence(text: str, toks: list[str], thresh: float = 0.5) -> bool:
    if not toks:
        return False
    hit = sum(1 for t in toks if t in text)
    return hit / len(toks) >= thresh


def state_text(turn_dir: Path) -> str:
    snap = turn_dir / "state_snapshot"
    if not snap.is_dir():
        return ""
    return "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in sorted(snap.glob("*.json"))).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = resolve_run(args.run)

    rows = []
    for rd in sorted(run.glob("turn_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1])):
        turn_dir = rd.parent
        try:
            j = json.loads(rd.read_text())["judge"]
        except Exception:
            continue
        if not isinstance(j, dict):
            continue
        mc = j.get("memory_checks") or {}
        checks = (mc if isinstance(mc, dict) else {}).get("story_facts") or []
        if not checks:
            continue
        ctx = (turn_dir / "context.txt").read_text(encoding="utf-8", errors="ignore").lower() if (turn_dir / "context.txt").is_file() else ""
        rep = (turn_dir / "reply.txt").read_text(encoding="utf-8", errors="ignore").lower() if (turn_dir / "reply.txt").is_file() else ""
        st = state_text(turn_dir)
        for c in checks:
            toks = tokens(c.get("fact", ""))
            rows.append({
                "turn": int(turn_dir.name.split("_")[1]),
                "fact": c.get("fact", "")[:90],
                "status": c.get("status"),
                "audited": c.get("status_audited"),
                "in_state": presence(st, toks),
                "in_context": presence(ctx, toks),
                "in_reply": presence(rep, toks),
                "state_quote": c.get("state_quote") or "",
                "quote_in_state": bool(c.get("state_quote")) and presence(st, tokens(c["state_quote"]), 0.6),
            })

    if not rows:
        sys.exit("no judge fact-checks found")

    print(f"=== judge attribution audit — {run.name} ({len(rows)} fact checks over "
          f"{len(set(r['turn'] for r in rows))} scored turns) ===\n")

    print("| verdict | n | in_state | in_context | in_reply | state_quote verifiable |")
    print("|---------|---|----------|------------|----------|------------------------|")
    for v in ("retained", "partial", "missing"):
        sub = [r for r in rows if r["status"] == v]
        if not sub:
            continue
        n = len(sub)
        print(f"| {v} | {n} | {sum(r['in_state'] for r in sub)}/{n} | "
              f"{sum(r['in_context'] for r in sub)}/{n} | {sum(r['in_reply'] for r in sub)}/{n} | "
              f"{sum(r['quote_in_state'] for r in sub)}/{sum(1 for r in sub if r['quote_in_state'] is not None)} |")

    print("\nGap attribution for facts judged NOT fully retained:")
    for v in ("partial", "missing"):
        sub = [r for r in rows if r["status"] == v]
        if not sub:
            continue
        write = sum(1 for r in sub if not r["in_state"] and not r["in_context"])
        retrie = sum(1 for r in sub if not r["in_state"] and r["in_context"])
        echo = sum(1 for r in sub if r["in_state"])
        print(f"  {v:8s} n={len(sub):3d}  writer-echo(state has it)={echo}  retrieval={retrie}  write-side={write}")

    bad = [r for r in rows if r["status"] == "retained" and r["state_quote"] and not r["quote_in_state"]]
    print(f"\nJudge inaccuracy: 'retained' with an unverifiable state_quote: {len(bad)}")
    for r in bad[:5]:
        print(f"  turn {r['turn']}: {r['fact']}")

    # does the score track state presence (what the judge claims to measure) or
    # reply usage (what the writer actually did)?
    print("\nPer-turn: judge score vs measured truth")
    print("| turn | memory_fidelity | in_state | in_reply |")
    print("|------|-----------------|----------|----------|")
    for rd in sorted(run.glob("turn_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1])):
        turn = int(rd.parent.name.split("_")[1])
        j = json.loads(rd.read_text()).get("judge") or {}
        mf = j.get("memory_fidelity")
        if mf is None:
            continue
        sub = [r for r in rows if r["turn"] == turn]
        if not sub:
            continue
        print(f"| {turn} | {mf} | {sum(r['in_state'] for r in sub)}/{len(sub)} | "
              f"{sum(r['in_reply'] for r in sub)}/{len(sub)} |")
    st_rows = [r for r in rows if r["in_state"]]
    print(f"\nOverall: the judge's checked facts are in state {len(st_rows)}/{len(rows)}; "
          f"the writer used {sum(r['in_reply'] for r in rows)}/{len(rows)} of them in prose.")

    # The composite conflates three different gaps. Split it with the judge's own
    # per-category scores so the axes read independently.
    print("\nThe judge's own categories (what memory_fidelity actually averages):")
    print("| turn | memory_fidelity | facts | notes | beats | claims penalty | my in_state | my in_reply |")
    print("|------|-----------------|-------|-------|-------|----------------|-------------|-------------|")
    for rd in sorted(run.glob("turn_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1])):
        turn = int(rd.parent.name.split("_")[1])
        j = json.loads(rd.read_text()).get("judge") or {}
        mf = j.get("memory_fidelity")
        bd = j.get("memory_breakdown") or {}
        cats = bd.get("categories") or {}
        sub = [r for r in rows if r["turn"] == turn]
        def s(k):
            c = cats.get(k) or {}
            return f"{c.get('score')}({c.get('coverage')})" if c else "—"
        pen = (bd.get("claims") or {}).get("penalty")
        if mf is None:
            continue
        print(f"| {turn} | {mf} | {s('facts')} | {s('notes')} | {s('beats')} | {pen} | "
              f"{sum(r['in_state'] for r in sub)}/{len(sub)} | {sum(r['in_reply'] for r in sub)}/{len(sub)} |")
    print("\nReading: facts = state retention (should match my in_state), notes+beats = writer echo,"
          "\nclaims penalty = stale-state audit. A low composite with high facts means the DSS memory is"
          "\nfine and the writer is not using it.")

    phantom = [r for r in rows if r["status"] == "retained" and not r["in_state"] and not r["in_context"]]
    print(f"Judge over-credit: 'retained' but absent from state AND context: {len(phantom)}")
    for r in phantom[:5]:
        print(f"  turn {r['turn']}: {r['fact']}")


if __name__ == "__main__":
    main()