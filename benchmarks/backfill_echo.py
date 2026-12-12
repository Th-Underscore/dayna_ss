"""Re-measure verbatim echo over finished soak runs with the fixed instrument.

`_verbatim_echo` used to break out of the self-axis comparison on the first
earlier reply that cleared min_span, so max_span reported the nearest match
rather than the worst one. Numbers produced before that fix are lower bounds;
this script recomputes them on disk so comparisons across runs are trustworthy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _load_soak_module(repo_benchmarks: Path):
    spec = importlib.util.spec_from_file_location("soakmod", repo_benchmarks / "long_horizon_soak.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["soakmod"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_history(m, result_path: Path) -> list[list[str]]:
    hist: list[list[str]] = []
    for n in sorted(int(p.name[5:]) for p in result_path.glob("turn_*")):
        try:
            r = json.load(open(result_path / f"turn_{n:03d}" / "result.json"))
        except Exception:
            continue
        if r.get("reply"):
            hist.append([r.get("user_input", ""), r["reply"]])
    return hist


def worst_span(m, a: str, b: str) -> int:
    return m._longest_common_span(m._words(a), m._words(b), 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--glob", default="shounen_adventure__*")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    m = _load_soak_module(here)
    out = []
    for d in sorted(Path(args.runs_dir).glob(args.glob)):
        hist = run_history(m, d)
        if len(hist) < 2:
            continue
        e = m._verbatim_echo(hist)
        # the old (buggy) reading, for the delta column
        old_self_max = max(
            (worst_span(m, hist[t][1], hist[p][1]) for t in range(1, len(hist))
             for p in range(t) if worst_span(m, hist[t][1], hist[p][1]) >= e["min_span"]),
            default=0,
        )
        rec = {
            "run": d.name, "replies": e["replies"],
            "self_replies": e["self"]["replies"], "self_max": e["self"]["max_span"],
            "self_labelled": e["self"]["labelled"], "self_turns": e["self"]["turns"],
            "cross_replies": e["cross"]["replies"], "cross_max": e["cross"]["max_span"],
            "cross_labelled": e["cross"]["labelled"],
            "old_self_max_first_match_only": old_self_max if old_self_max else None,
        }
        out.append(rec)

    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"{'run':<26} {'n':>4} {'self':>5} {'smax':>5} {'lab':>4} {'cross':>5} {'cmax':>5} {'old_smax':>9}")
    for r in out:
        print(f"{r['run']:<26} {r['replies']:>4} {r['self_replies']:>5} "
              f"{r['self_max']:>5} {r['self_labelled']:>4} {r['cross_replies']:>5} "
              f"{r['cross_max']:>5} {r['old_self_max_first_match_only'] or 0:>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())