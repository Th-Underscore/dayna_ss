#!/usr/bin/env python3
"""Find time gaps in a soak log to identify hangs, stalls, and cooldowns.

Parses [HH:MM:SS.mmm] timestamps from the log and reports gaps above a
threshold, categorised by the log lines that bracket them.

Usage:
  python3 analyze_gaps.py <log_path> [--min-gap 30] [--top 20]
                         [--category PATTERN]

  --min-gap    Minimum gap in seconds to report (default: 30)
  --top       Show only the N largest gaps (default: all)
  --category  Regex to filter which gaps to show (e.g. "503", "generating")
"""
import re
import sys
from pathlib import Path

TS_RE = re.compile(r'^\[([0-9]{2}):([0-9]{2}):([0-9]{2}\.[0-9]{3})\]')


def categorise(before: str, after: str) -> str:
    """Assign a category to a gap based on the bracketing log lines."""
    combined = before + " " + after
    if "HTTP 503" in before or "HTTP 503" in after:
        if "cooling down" in combined:
            return "503+cooldown"
        return "503+rotation"
    if "cloud call FAILED" in after or "network error" in after:
        return "network-error"
    if "generating" in before and "generating" in after:
        return "sse-stall"
    if "generating" in before and "503" in after:
        return "sse-stall→503"
    if "generating" in after and "503" in before:
        return "503→sse-stall"
    if "local-call" in before or "local:" in before:
        return "local-dss"
    if "judge" in combined or "auditor" in combined:
        return "cloud-judge"
    if "guide" in combined:
        return "cloud-guide"
    return "other"


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <log_path> [--min-gap 30] [--top N] [--category REGEX]")
        sys.exit(1)

    log_path = Path(sys.argv[1])
    min_gap = 30
    top_n = 0
    cat_filter = None

    args = sys.argv[2:]
    for i, arg in enumerate(args):
        if arg == "--min-gap" and i + 1 < len(args):
            min_gap = float(args[i + 1])
        elif arg == "--top" and i + 1 < len(args):
            top_n = int(args[i + 1])
        elif arg == "--category" and i + 1 < len(args):
            cat_filter = re.compile(args[i + 1], re.IGNORECASE)

    entries = []
    with open(log_path) as f:
        for line in f:
            m = TS_RE.match(line)
            if m:
                h, mnt, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
                t = h * 3600 + mnt * 60 + s
                entries.append((t, line.rstrip()))

    if len(entries) < 2:
        print("Not enough timestamped lines.")
        sys.exit(1)

    total_dur = entries[-1][0] - entries[0][0]
    n_turns = len(set(
        int(m.group(1)) for _, line in entries
        if (m := re.search(r'done: turn (\d+)', line))
    ))

    print(f"Log: {log_path.name}")
    print(f"Lines: {len(entries)}  |  Duration: {total_dur/60:.1f} min  |  Turns: {n_turns}")
    print(f"Avg turn: {total_dur/max(n_turns,1):.0f}s")
    print()

    gaps = []
    for i in range(1, len(entries)):
        delta = entries[i][0] - entries[i - 1][0]
        if delta >= min_gap:
            before = entries[i - 1][1]
            after = entries[i][1]
            cat = categorise(before, after)
            gaps.append((delta, before, after, cat))

    if cat_filter:
        gaps = [g for g in gaps if cat_filter.search(g[3])]

    if top_n:
        gaps.sort(key=lambda g: -g[0])
        gaps = gaps[:top_n]

    # Summary by category
    from collections import defaultdict
    cat_stats = defaultdict(lambda: {"count": 0, "time": 0})
    for delta, _, _, cat in gaps:
        cat_stats[cat]["count"] += 1
        cat_stats[cat]["time"] += delta

    total_gap_time = sum(v["time"] for v in cat_stats.values())
    print(f"Gaps ≥ {min_gap:.0f}s: {len(gaps)}  |  Total: {total_gap_time/60:.1f} min  |  {total_gap_time/total_dur*100:.1f}% of run")
    print()
    print(f"{'Category':<20} {'Count':>6} {'Time (min)':>11} {'Avg (s)':>9}")
    print(f"{'-'*20} {'-'*6} {'-'*11} {'-'*9}")
    for cat in sorted(cat_stats, key=lambda c: -cat_stats[c]["time"]):
        v = cat_stats[cat]
        print(f"{cat:<20} {v['count']:>6} {v['time']/60:>11.1f} {v['time']/v['count']:>9.0f}")
    print()

    # Detail table
    print(f"{'Gap':>8}  {'Category':<20} {'Before':<55}  After")
    print(f"{'-'*8}  {'-'*20} {'-'*55}  {'-'*55}")
    for delta, before, after, cat in gaps:
        b = before.replace("[2026-11-05 ", "").replace("[2026-11-04 ", "")
        a = after.replace("[2026-11-05 ", "").replace("[2026-11-04 ", "")
        if len(b) > 53:
            b = "..." + b[-50:]
        if len(a) > 53:
            a = "..." + a[-50:]
        print(f"{delta:>6.0f}s  {cat:<20} {b:<55}  {a}")


if __name__ == "__main__":
    main()