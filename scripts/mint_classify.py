"""Offline classification of minted character entries (the 3.6 gate).

Decides whether 3.6 (shared names-only enumeration + deterministic routing) is
justified, using runs already on disk and no LLM. Junk is classified by shape,
mirroring the classes measured by hand on s605: unnamed presences without a
stable designation, descriptive clauses, and aggregates/crowds.

An entry is a junk candidate only if it looks non-referential AND no other
entry's name is a token-subset of it (that is the reidentify case, not junk).
"""
from __future__ import annotations

import argparse
import json
import re
from run_paths import RUNS_ROOT, resolve_run
from pathlib import Path


def _tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", (name or "").lower()))


def _noun_phrase_shape(name: str) -> str:
    """Determiner/word-count shape, the cheap signal for a descriptive clause."""
    t = (name or "").strip()
    words = t.split()
    if not words:
        return "empty"
    if re.fullmatch(r"(the|a|an)\b[\w\s'-]*", t.lower()):
        return "determiner-led"
    if len(words) >= 6:
        return "long-clause"
    return "plain"


def classify(name: str, all_names: list[str]) -> str:
    n = (name or "").strip()
    if not n:
        return "empty"
    low = n.lower()
    nt = _tokens(n)
    # aggregate/crowd markers (the last commit's target)
    if re.search(r"\b(crowd|groups? of|dozens|hundreds|applicants|guards|watchers|others|people|folk|masses)\b", low):
        return "aggregate"
    # a subset of another entry's name -> reidentify (Master Vance / Master Orrel Vance)
    for other in all_names:
        if other == n:
            continue
        ot = _tokens(other)
        if nt and (nt <= ot or ot <= nt):
            return "partial-restatement"
    # A determiner-led name is fine as a stable designation ("the Examiner") but
    # junk once it carries a verb or a clause: "the one who just passed the gate"
    # is a description, not a name.
    words = n.split()
    shape = _noun_phrase_shape(n)
    if re.fullmatch(r"(the|a|an)\b[\w'-]+", low):
        return "referential"
    if shape == "long-clause":
        return "descriptive-clause"
    if re.search(r"\b(who|that|which|whose|just|passed|wearing|holding|standing|sitting|waiting|comes|goes)\b", low):
        return "descriptive-clause"
    if len(words) > 3:
        return "descriptive-clause"
    if re.search(r"[,;:]", n):
        return "clause-with-punctuation"
    return "referential"


def scan(run_dir: Path) -> dict:
    p = run_dir / "sandbox" / "user_data" / "history"
    snap = run_dir / "state_snapshot"
    results: dict[str, dict] = {}

    # Prefer the per-turn snapshots (last one wins), else the sandbox state.
    chars = None
    snaps = sorted(run_dir.glob("turn_*/state_snapshot/characters.json"))
    if snaps:
        try:
            chars = json.load(open(snaps[-1], encoding="utf-8"))
        except Exception:
            chars = None
    if chars is None:
        for f in sorted(p.rglob("characters.json")):
            try:
                chars = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
    if not isinstance(chars, dict):
        return {}
    # snapshots wrap the map once: {"entries": {name: {...}}}
    if "entries" in chars and isinstance(chars["entries"], dict) and len(chars) <= 2:
        chars = chars["entries"]
    names = list(chars.keys())
    counts: dict[str, list[str]] = {}
    for n in names:
        c = classify(n, names)
        counts.setdefault(c, []).append(n)
    results["characters"] = {"total": len(names), "by_class": {k: sorted(v) for k, v in counts.items()}}
    junk = sum(len(v) for k, v in counts.items() if k != "referential" and k != "partial-restatement")
    results["characters"]["junk"] = junk
    results["characters"]["junk_share"] = junk / len(names) if names else 0.0
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS_ROOT))
    ap.add_argument("--glob", default="shounen_adventure__*")
    args = ap.parse_args()

    worst = 0.0
    print(f"{'run':<26} {'n':>4} {'junk':>5} {'share':>7}  classes")
    for d in sorted(Path(args.runs_dir).glob(args.glob)):
        r = scan(d)
        c = r.get("characters")
        if not c:
            continue
        worst = max(worst, c["junk_share"])
        classes = ", ".join(f"{k}={len(v)}" for k, v in sorted(c["by_class"].items()))
        print(f"{d.name:<26} {c['total']:>4} {c['junk']:>5} {c['junk_share']*100:>6.1f}%  {classes}")
    print(f"\nworst junk share across runs: {worst*100:.1f}%")
    print("3.6 gate (measured by hand on s605/s623/s624): junk share under ~10% and no")
    print("cross-subject duplication. This script measures only the junk half; the")
    print("duplication half needs the cross-subject rosters, which it does not have.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())