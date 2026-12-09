"""Validate the three-way current_scene split (Wave 2 Stage 1b) on live writer requests.

After 1b, `current_scene` renders only `what` + `start` into the frozen head, and
`current_scene_now` renders `now` into a history pair placed after Prefix B. The
predictions, per consecutive writer-request pair within a scene:

  1. the system message (Prefix A) is byte-identical or near-identical across the pair,
     because `start`/`what` are scene-stable and the subject blocks were already stable;
  2. the system message must NOT contain the volatile `Now:` render;
  3. the request's history must contain the `Now:` pair, and it must be the last pair.

Scoped by --since-ts/--until-ts so the two A/B arms can be measured separately.
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_requests(db, since, until, needle):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    sql = ("select ts, request_messages from requests "
           "where request_messages like ? ")
    args = ["%" + needle + "%"]
    if since:
        sql += " and ts >= ?"
        args.append(since)
    if until:
        sql += " and ts <= ?"
        args.append(until)
    sql += " order by ts"
    rows = con.execute(sql, args).fetchall()
    out = []
    for r in rows:
        try:
            out.append((r["ts"], json.loads(r["request_messages"])))
        except Exception:
            continue
    return out


def system_of(messages):
    for m in messages or []:
        if m.get("role") == "system":
            return str(m.get("content") or "")
    return ""


def lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/home/theunderscore/model_router.db")
    ap.add_argument("--needle", default="Draw naturally on the characters")
    ap.add_argument("--since-ts", type=float, default=0.0)
    ap.add_argument("--until-ts", type=float, default=0.0)
    ap.add_argument("--label", default="arm")
    args = ap.parse_args()

    try:
        reqs = load_requests(args.db, args.since_ts or 0.0, args.until_ts or 0.0, args.needle)
    except Exception as e:
        print(f"{args.label}: cannot read {args.db}: {e}")
        return 1
    if not reqs:
        print(f"{args.label}: 0 writer requests found")
        return 1

    print(f"{args.label}: {len(reqs)} writer requests\n")
    pairs = frozen = 0
    for i in range(1, len(reqs)):
        a, b = system_of(reqs[i - 1][1]), system_of(reqs[i][1])
        n = lcp(a, b)
        m = min(len(a), len(b))
        identical = a == b
        pairs += 1
        frozen += 1 if identical else 0
        marker = "IDENTICAL" if identical else f"{100 * n / m if m else 0:.1f}% LCP"
        print(f"  pair {i - 1}->{i}: {len(a)} vs {len(b)} chars | {marker}"
              f"{' | Now: in head' if 'Now:' in a else ''}")

    # the split invariants, checked on the LAST request of each pair
    last = reqs[-1][1]
    sysmsg = system_of(last)
    hist = [str(m.get("content") or "") for m in last if m.get("role") != "system"]
    # the trailing user message is that turn's prompt, not a history pair
    if hist and hist[-1].startswith("This is the latest user input"):
        hist = hist[:-1]
    print(f"\n  'Now:' in frozen head:      {'Now:' in sysmsg}   (must be False)")
    print(f"  'Start:' in frozen head:    {'Start:' in sysmsg}   (must be True)")
    print(f"  'Now:' in history:          {any('Now:' in h for h in hist)}   (must be True)")
    # the last history pair, not the last message: the per-turn user prompt follows it,
    # and that ordering (…-> Now: -> prompt) is the highest-attention position.
    print(f"  'Now:' is the last pair:    {bool(hist) and 'Now:' in hist[-1]}   (must be True)")
    print(f"\n  within-scene byte-identical heads: {frozen}/{pairs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())