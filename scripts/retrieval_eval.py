#!/usr/bin/env python3
"""R0 retrieval eval: replay a recorded soak run offline (no LLM, no GPU).

For each checkpoint turn, scores the rendered writer context (`turn_*/context.txt`)
and the DSS state snapshot (`turn_*/state_snapshot/`) against the spreadsheet's
planted notes (the gold facts), and reports:

  - ctx recall:     share of established notes visible in the RENDERED context
  - state recall:   share of established notes visible in the DSS STATE
  - the split:      state_hits - ctx_hits isolates retrieval gaps; notes missing
                    from both are write-side gaps
  - tokens per gold hit: rendered context size (chars/4 proxy) over ctx hits
  - context growth: per-turn rendered context size trend
  - judge correlation: memory_fidelity per scored turn alongside ctx recall

v1 is offline scoring. The live-replay mode (retrieve_context per checkpoint:
false-seed rate, stale re-serve, knowledge stance render) is phase 2.

Usage:
  python3 scripts/retrieval_eval.py --run shounen_adventure__XXX [--every 5] [--out docs/x.md]
"""
import argparse
import json
import re
import sys
import unicodedata
from run_paths import RUNS_ROOT, resolve_run
from pathlib import Path


def norm_text(s: str) -> str:
    """NFKD, strip combining marks, unify dash/quote variants, collapse whitespace.

    The writer emits unicode prose (curly quotes, en/em dashes); ASCII-exact
    needle matching silently misses "red\u2011thread"-style spellings.
    """
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"[\u2018\u2019]", "'", s)
    s = re.sub(r"[\u201c\u201d]", '"', s)
    return re.sub(r"\s+", " ", s).lower()


def load_notes(spreadsheet_path: Path):
    sheet = json.loads(spreadsheet_path.read_text(encoding="utf-8"))
    notes = []
    for n in sheet.get("notes", []):
        plant = n.get("plant") or {}
        rec = n.get("recall") or {}
        needle = n.get("needle") or ""
        syns = n.get("needle_syns") or []
        terms = [needle] + [s for s in syns if s]
        notes.append({
            "id": n.get("id"),
            "type": n.get("type"),
            "plant_turn": plant.get("turn", 0) or 0,
            "due_turn": rec.get("due"),
            "terms": [t.lower() for t in terms if t],
        })
    return sheet, notes


def collect_state_text(snapshot_dir: Path) -> str:
    parts = []
    for f in sorted(snapshot_dir.glob("*.json")):
        try:
            parts.append(f.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return norm_text("\n".join(parts))


def judge_memory(result_path: Path):
    """Extract judge memory_fidelity + fact-check status counts from result.json."""
    try:
        r = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    j = r.get("judge") or {}
    if not j:
        return None
    mc = j.get("memory_checks") or {}
    facts = mc.get("story_facts") or []
    counts = {}
    for f in facts:
        counts[f.get("status", "?")] = counts.get(f.get("status", "?"), 0) + 1
    return {
        "memory_fidelity": j.get("memory_fidelity"),
        "style": j.get("style_score"),
        "quality": j.get("quality_score"),
        "fact_statuses": counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory: a path or a bare run name")
    ap.add_argument("--spreadsheet", default=None, help="defaults to the run's manifest sheet")
    ap.add_argument("--every", type=int, default=5, help="checkpoint interval in turns")
    ap.add_argument("--out", default=None, help="markdown output path")
    args = ap.parse_args()

    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    seed = manifest["args"].get("seed")

    sheet_path = Path(args.spreadsheet) if args.spreadsheet else Path(manifest["args"]["spreadsheet"])
    if not sheet_path.is_absolute():
        sheet_path = Path.cwd() / sheet_path
    sheet, notes = load_notes(sheet_path)

    turn_dirs = sorted(run.glob("turn_*"), key=lambda p: int(p.name.split("_")[1]))
    if not turn_dirs:
        sys.exit(f"no turn dirs in {run}")

    rows = []
    per_note = {}  # note_id -> {ctx_turns, state_turns}
    prose = ""  # accumulated writer replies (the story so far)
    echoed_once = {}
    for td in turn_dirs:
        turn = int(td.name.split("_")[1])
        reply_path = td / "reply.txt"
        if reply_path.is_file():
            prose += "\n" + norm_text(reply_path.read_text(encoding="utf-8", errors="ignore"))
        if turn % args.every:
            continue
        ctx_path = td / "context.txt"
        snap = td / "state_snapshot"
        if not ctx_path.is_file():
            continue
        ctx = norm_text(ctx_path.read_text(encoding="utf-8", errors="ignore"))
        state = collect_state_text(snap) if snap.is_dir() else ""

        # gold = planted by this turn AND actually echoed in the story; a needle the
        # writer never used is a writer-side miss, not a DSS retrieval gap
        established = [n for n in notes if n["plant_turn"] <= turn and n["terms"]]
        gold = [n for n in established if any(t in prose for t in n["terms"])]
        for n in established:
            if any(t in prose for t in n["terms"]):
                echoed_once[n["id"]] = True
        ctx_hits = state_hits = 0
        misses_ctx, misses_state = [], []
        for n in gold:
            hit_ctx = any(t in ctx for t in n["terms"])
            hit_state = any(t in state for t in n["terms"])
            ctx_hits += hit_ctx
            state_hits += hit_state
            if not hit_ctx:
                misses_ctx.append(n["id"])
            if not hit_state:
                misses_state.append(n["id"])
            rec = per_note.setdefault(n["id"], {"ctx": 0, "state": 0, "n": 0})
            rec["n"] += 1
            rec["ctx"] += hit_ctx
            rec["state"] += hit_state

        jr = judge_memory(td / "result.json")
        row_types = {}
        for n in gold:
            t = row_types.setdefault(n["type"], [0, 0, 0])
            t[2] += 1
            t[0] += any(x in ctx for x in n["terms"])
            t[1] += any(x in state for x in n["terms"])
        rows.append({
            "turn": turn,
            "by_type": row_types,
            "ctx_chars": len(ctx),
            "gold": len(gold),
            "established": len(established),
            "ctx_hits": ctx_hits,
            "state_hits": state_hits,
            "ctx_recall": ctx_hits / max(1, len(established)),
            "state_recall": state_hits / max(1, len(established)),
            "retrieval_only_gap": [i for i in misses_ctx if i not in misses_state],
            "write_gap": misses_state,
            "judge": jr,
        })

    lines = []
    lines.append(f"# R0 retrieval replay — {run.name} (seed {seed})")
    lines.append(f"sheet: {sheet_path.name} · checkpoints every {args.every} turns · {len(rows)} checkpoints\n")
    lines.append("| turn | ctx chars | gold (est.) | ctx recall | state recall | retr-only gap | write gap | judge mem |")
    lines.append("|------|-----------|-------------|------------|--------------|---------------|-----------|-----------|")
    for r in rows:
        jm = r["judge"]["memory_fidelity"] if r["judge"] else None
        fs = "/".join(str(v) for v in r["judge"]["fact_statuses"].values()) if r["judge"] else ""
        lines.append(
            f"| {r['turn']} | {r['ctx_chars']:,} | {r['gold']} ({r['established']}) | "
            f"{r['ctx_recall']:.2f} | {r['state_recall']:.2f} | "
            f"{len(r['retrieval_only_gap'])} | {len(r['write_gap'])} | "
            f"{jm if jm is not None else '—'} {fs}|"
        )
    lines.append("")

    # per-type aggregates over the last third of the run (steady state)
    tail = rows[len(rows) * 2 // 3:] if len(rows) >= 3 else rows
    by_type = {}
    for r in tail:
        for t_name, (ctx_n, state_n, tot) in r["by_type"].items():
            t = by_type.setdefault(t_name, {"ctx": 0, "state": 0, "n": 0})
            t["ctx"] += ctx_n; t["state"] += state_n; t["n"] += tot
    if by_type:
        lines.append("## Steady-state recall by note type (last third of checkpoints)\n")
        lines.append("| type | ctx recall | state recall |")
        lines.append("|------|------------|--------------|")
        for t, v in sorted(by_type.items(), key=lambda kv: kv[1]["ctx"] / max(1, kv[1]["n"])):
            lines.append(f"| {t} | {v['ctx']/max(1,v['n']):.2f} | {v['state']/max(1,v['n']):.2f} |")
        lines.append("")

    never = [n["id"] for n in notes if n["terms"] and n["id"] not in echoed_once]
    last_turn = rows[-1]["turn"] if rows else 0
    established_total = len([n for n in notes if n["terms"] and n["plant_turn"] <= last_turn])
    lines.append(
        f"## Writer echo: {len(echoed_once)}/{established_total} established needle-notes echoed"
        f" (of {len([n for n in notes if n['terms']])} total; the rest plant after turn {last_turn})"
    )
    if never:
        lines.append(f"Never appeared in the story (writer-side, not a DSS gap): {', '.join(never[:30])}")
    worst = sorted(
        (nid for nid, rec in per_note.items() if rec["state"] / max(1, rec["n"]) < 0.5)
    )
    if worst:
        lines.append(f"## Notes below 50% state recall ({len(worst)}): {', '.join(worst[:25])}\n")

    report = "\n".join(lines)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"wrote {out}")
    print(report)


if __name__ == "__main__":
    main()