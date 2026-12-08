"""Measure whether the scene-stable prefix freeze helps the WRITER call.

The metric is `local-call reply/generate` TTFT from a soak log — the reply call only, not
DataSummarizer or MessageSummarizer. Those run their own calls and their own slowdowns, and
a whole-run average mixes them in.

Per-request verification comes from the oaiproxy db on :5007 (/home/theunderscore/model_router.db):
for consecutive writer requests, the shared-prefix length is computed directly from the
request_messages, which is the byte stream the model is actually given.

Usage:
  python3 measure_prefix_freeze.py --log runs/logs/<log>.log [--db /home/theunderscore/model_router.db]
"""
import argparse
import json
import re
import sqlite3
import statistics
from pathlib import Path

REPLY_RE = re.compile(r"local-call reply/generate:\s+ttft=([\d.]+|—)s\s+total=([\d.]+)s\s+in=(\d+)")
WRITER_FILTER = "%Draw naturally on the characters%"


def reply_ttfts(log_path: Path) -> list[dict]:
    """Per-turn reply-call TTFT/total/in-tokens, in log order."""
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = REPLY_RE.search(line)
        if not m:
            continue
        rows.append({
            "ttft": float(m.group(1)) if m.group(1) != "—" else None,
            "total": float(m.group(2)),
            "in_tokens": int(m.group(3)),
        })
    return rows


def writer_requests(db_path: Path, since_ts: float = 0.0,
                   until_ts: float = float("inf")) -> list[dict]:
    """Writer requests (system prompt + history) from the oaiproxy db, oldest first."""
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "select ts, request_messages from requests where request_messages like ? "
        "and ts > ? and ts < ? order by ts",
        (WRITER_FILTER, since_ts, until_ts),
    ).fetchall()
    con.close()
    out = []
    for r in rows:
        try:
            msgs = json.loads(r["request_messages"])
        except Exception:
            continue
        sysmsg = next((str(m.get("content") or "") for m in msgs if m.get("role") == "system"), "")
        out.append({"ts": r["ts"], "system": sysmsg, "n_msgs": len(msgs)})
    return out


def prefix_report(reqs: list[dict]) -> list[dict]:
    """For each consecutive pair, the longest common byte prefix and where it ends.

    The head is everything before SCENE FOCUS. `head_frozen` is the metric that matters:
    the head bytes are identical, so every later section sits at the same sequence offset
    and vLLM APC can reuse the whole cached region. Divergence inside the head means the
    cache did not serve (a scene boundary, or the freeze flag was off).
    """
    out = []
    for i in range(1, len(reqs)):
        a, b = reqs[i - 1]["system"], reqs[i]["system"]
        def split(s):
            j = s.find("SCENE FOCUS:")
            return (s[:j], s[j:]) if j >= 0 else (s, "")
        ha, ta = split(a)
        hb, tb = split(b)
        n = 0
        lim = min(len(ha), len(hb))
        while n < lim and ha[n] == hb[n]:
            n += 1
        head_frozen = (ha == hb)
        if not head_frozen:
            for probe in ("SCENE FOCUS:", "CURRENT CONTEXT (retrieved subjects):"):
                j = ha.find(probe)
                if 0 <= j < n:
                    break
        out.append({
            "pair": f"{i - 1}->{i}",
            "shared_prefix": n,
            "len_a": len(a), "len_b": len(b),
            "head_a": len(ha), "head_b": len(hb),
            "head_frozen": head_frozen,
            "first_head_diff": n if not head_frozen else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--db", default="/home/theunderscore/model_router.db")
    ap.add_argument("--since-ts", type=float, default=0.0, help="epoch; skip requests before this")
    ap.add_argument("--until-ts", type=float, default=float("inf"), help="epoch; skip requests at/after this")
    args = ap.parse_args()

    rows = reply_ttfts(Path(args.log))
    if not rows:
        raise SystemExit(f"no reply/generate ttft lines in {args.log}")
    ttfts = [r["ttft"] for r in rows if r["ttft"] is not None]
    ins = [r["in_tokens"] for r in rows]
    print(f"reply calls: {len(rows)} (with TTFT: {len(ttfts)})")
    if ttfts:
        print(f"  TTFT  p50 {statistics.median(ttfts):.2f}s  mean {statistics.mean(ttfts):.2f}s  "
              f"min {min(ttfts):.2f}  max {max(ttfts):.2f}")
    print(f"  in-tokens median {statistics.median(ins):.0f}  max {max(ins)}")

    if Path(args.db).exists():
        reqs = writer_requests(Path(args.db), args.since_ts, args.until_ts)
        print(f"\nwriter requests in db (since {args.since_ts:.0f}): {len(reqs)}")
        rep = prefix_report(reqs)
        for r in rep:
            tag = "HEAD FROZEN" if r["head_frozen"] else f"head differs @ {r['first_head_diff']}"
            print(f"  {r['pair']:<8} head {r['head_a']}->{r['head_b']:<7} {tag:<22} "
                  f"total {r['len_a']}->{r['len_b']}")
        frozen = sum(1 for r in rep if r["head_frozen"])
        print(f"\n  within-scene pairs with a byte-identical head: {frozen}/{len(rep)}")
    else:
        print(f"\n(no oaiproxy db at {args.db} — TTFT-only run)")


if __name__ == "__main__":
    main()