"""Hand-derive an in-world glossary block and prepare the 4.6 replay probe.

The 4.6 question is whether a glossary moves the writer, not whether the schema
can express one. This script does the CPU-only half: it derives a candidate
glossary from a run's knowledge state and writes the replay fixture, so the
actual LLM replay is a single command once the GPUs are free.

Derivation is deliberately dumb — leading-token-pair families — because the point
is to measure whether a *correct* glossary helps the writer, not whether this
particular heuristic finds every family.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from run_paths import RUNS_ROOT, resolve_run
from pathlib import Path


def _families(entries: dict) -> dict[str, list[str]]:
    fam: dict[str, list[str]] = defaultdict(list)
    for k in entries:
        toks = k.split("_")
        head = "_".join(toks[:2]) if len(toks) > 1 else k
        fam[head].append(k)
    return {h: sorted(v) for h, v in fam.items() if len(v) >= 2}


def _term_of(family_head: str, entry_keys: list[str]) -> str:
    """The in-world form: the family head with underscores as spaces."""
    return family_head.replace("_", " ").strip()


def derive(run_dir: Path) -> dict:
    snaps = sorted(run_dir.glob("turn_*/state_snapshot/knowledge.json"))
    if not snaps:
        return {}
    raw = json.load(open(snaps[-1], encoding="utf-8"))
    entries = raw.get("entries", raw)
    fams = _families(entries)
    gloss = []
    for head, keys in sorted(fams.items(), key=lambda kv: -len(kv[1])):
        gloss.append({
            "term": _term_of(head, keys),
            "entries": keys,
            "n": len(keys),
            "facts": [entries[k].get("fact", "") for k in keys if isinstance(entries[k], dict)],
        })
    return {"run": run_dir.name, "snapshot": str(snaps[-1].name),
            "knowledge_entries": len(entries), "families": len(fams),
            "entries_in_families": sum(len(v) for v in fams.values()),
            "glossary": gloss}


def render(g: dict, cap: int = 8) -> str:
    lines = ["IN-WORLD TERMS (as this story uses them):", ""]
    for item in g.get("glossary", [])[:cap]:
        lines.append(f"- {item['term']}")
        for f in item["facts"]:
            if f:
                lines.append(f"    {f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir name or path")
    ap.add_argument("--out", default=None, help="write the rendered block here")
    ap.add_argument("--cap", type=int, default=8)
    args = ap.parse_args()

    d = Path(args.run)
    if not d.exists():
        cand = resolve_run(args.run)
        d = cand if cand.exists() else d
    g = derive(d)
    if not g:
        print(f"  no knowledge snapshot under {d}")
        return 1

    print(f"  run: {g['run']}  snapshot: {g['snapshot']}")
    print(f"  knowledge entries: {g['knowledge_entries']}")
    print(f"  families (2+ sharing a leading token pair): {g['families']}")
    print(f"  entries inside those families: {g['entries_in_families']} "
          f"({100*g['entries_in_families']/g['knowledge_entries']:.0f}%)")
    print()
    for item in g["glossary"]:
        print(f"  [{item['n']}] {item['term']}")
        for f in item["facts"]:
            print(f"        {f[:100]}")
    print()
    block = render(g, args.cap)
    print("--- rendered glossary block ---")
    print(block)
    if args.out:
        Path(args.out).write_text(block, encoding="utf-8")
        print(f"\n  written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())