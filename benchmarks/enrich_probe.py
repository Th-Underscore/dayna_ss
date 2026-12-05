#!/usr/bin/env python3
"""Probe: does an UNUSED-DETAIL block fix the focus director's needle misses?

Hypothesis from the turn-058 A/B (docs/level2_director_ab.md): the director's
picks stayed scene-internal because (a) its roster was flat-scored and all-character
and (b) it never saw which ESTABLISHED details have not surfaced. This probe adds
exactly that signal — high-importance entities absent from the current scene cast,
the "carried but unweaved" set — to the real captured director prompt, regenerates
the directive once, and replays the writer against it.

Usage (server up):
  python3 enrich_probe.py --turn benchmarks/../runs/shounen_adventure__instr2cap/turn_058 \
      --fixture fixtures/writer_replay/turn058 --n 5 [--out docs/replay_turn058_enriched.md]
"""
import argparse
import json
import re
import statistics
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from writer_replay import call, score  # noqa: E402

HERE = Path(__file__).resolve().parent


def load(stem: Path):
    req = json.loads((stem.with_name(stem.name + "_writer_request.json")).read_text())
    dreq = json.loads((stem.with_name(stem.name + "_director_request.json")).read_text())
    man = json.loads((stem.with_name(stem.name + "_manifest.json")).read_text())
    return req, dreq, man


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).strip()


def _matches(name: str, present: set[str]) -> bool:
    """Scene cast names and entity keys differ in form ("Kira" vs "Kira Hakari");
    count either side containing the other as a match, with a length floor so
    short tokens ('the thing') don't match everything."""
    n = _norm(name)
    if len(n) < 4:
        return False
    for p in present:
        if len(p) < 4:
            continue
        if n in p or p in n:
            return True
    return False


def scene_present(turn_dir: Path) -> set[str]:
    cs = json.loads((turn_dir / "state_snapshot" / "current_scene.json").read_text())
    names = set()
    for key in ("now", "start"):
        who = (cs.get(key) or {}).get("who") or {}
        for bucket in ("characters", "groups", "elements"):
            v = who.get(bucket) or {}
            vals = v.keys() if isinstance(v, dict) else v
            for x in vals or []:
                names.add(_norm(x if isinstance(x, str) else (x.get("name") if isinstance(x, dict) else x)))
    return names


def unused_block(turn_dir: Path, limit: int = 6) -> str:
    snap = turn_dir / "state_snapshot"
    present = scene_present(turn_dir)
    cands = []
    # The writer's echo gap is carried props and established relationships, so
    # elements carry the block; characters join only at high importance (the
    # protagonists are always scene-present anyway once matching is correct).
    for f, etype, floor in (("elements.json", "element", 20), ("characters.json", "character", 60)):
        data = json.loads((snap / f).read_text())
        for name, e in (data.get("entries") or {}).items():
            if _matches(name, present):
                continue
            imp = (e.get("importance") or {}).get("score")
            if isinstance(imp, (int, float)) and imp >= floor:
                cands.append((imp, etype, name))
    cands.sort(reverse=True)
    if not cands:
        return ""
    lines = [f"  - {name} ({etype}, importance {imp})" for imp, etype, name in cands[:limit]]
    return (
        "NOT YET SURFACED (established and consequential, but NOT part of the current "
        "scene's cast — details a reply can carry forward; prefer these when they fit "
        "the moment):\n" + "\n".join(lines) + "\n\n"
    )


def replace_block(writer_msg: str, new_directive: str) -> str:
    return re.sub(
        r'INSTRUCTIONS TO FOLLOW:\s*"""\n.*?\n"""',
        'INSTRUCTIONS TO FOLLOW:\n"""\n' + new_directive.strip() + '\n"""',
        writer_msg, count=1, flags=re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turn", required=True, help="run turn dir holding state_snapshot/")
    ap.add_argument("--fixture", default="fixtures/writer_replay/turn058")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--base", default="http://127.0.0.1:5008/v1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    stem = HERE / args.fixture
    wreq, dreq, man = load(stem)
    turn_dir = Path(args.turn)
    block = unused_block(turn_dir)
    if not block:
        sys.exit("no unused-detail candidates derived (scene covers everything?)")
    print("=== derived NOT YET SURFACED block ===")
    print(block)

    models = json.loads(urllib.request.urlopen(args.base + "/models", timeout=30).read())
    cand = [m["id"] for m in models.get("data", [])]
    model = next((m for m in (dreq.get("params", {}).get("model"), "gemma-4-26b-a4b",
                              "textgen/gemma-4-26b-a4b") if m in cand), None)
    if not model:
        sys.exit(f"model not found on {args.base}: {cand[:6]}")

    # 1. one enriched director call: insert the block right after the candidate roster
    dmsgs = [dict(m) for m in dreq["request_messages"]]
    content = dmsgs[-1]["content"] if isinstance(dmsgs[-1]["content"], str) else str(dmsgs[-1]["content"])
    if "FORMAT (plain text only" in content:
        content = content.replace("FORMAT (plain text only", block + "FORMAT (plain text only", 1)
    else:
        content += "\n\n" + block
    dmsgs[-1]["content"] = content
    d = call(args.base, model, dmsgs, dreq.get("params") or {}, timeout=600)
    print("=== enriched director output ===")
    print(d["content"][:500])

    # 2. replay the writer with the new directive, and with the original for a paired read
    wmessages = [dict(m) for m in wreq["request_messages"]]
    needles, roster = man.get("needles", []), man.get("roster", [])
    arms = {
        "level2+enriched": replace_block(wmessages[-1]["content"], d["content"]),
        "level2+original": wmessages[-1]["content"],
    }
    results = {}
    for arm, final_msg in arms.items():
        msgs = [dict(m) for m in wmessages]
        msgs[-1]["content"] = final_msg
        rows = []
        for i in range(args.n):
            try:
                r = call(args.base, model, msgs, wreq.get("params") or {}, timeout=600)
            except Exception as e:
                print(f"  [{arm}] call {i} failed: {e}")
                continue
            s = score(r["content"], roster, needles)
            s.update({"words": len(r["content"].split()), "dt": r["dt"]})
            rows.append(s)
            print(f"  [{arm}] {i+1}/{args.n}: named={s['n_named']} planted={s['n_planted']} "
                  f"words={s['words']} {s['dt']:.0f}s")
        if rows:
            results[arm] = rows

    lines = [f"# Enriched-director replay — {args.fixture} (n={args.n})", ""]
    lines.append("| arm | named/roster | planted/needles | words | s/call |")
    lines.append("|-----|--------------|-----------------|-------|--------|")
    for arm, rows in results.items():
        nw = statistics.mean(r["n_named"] for r in rows)
        np_ = statistics.mean(r["n_planted"] for r in rows)
        w = statistics.mean(r["words"] for r in rows)
        dt = statistics.mean(r["dt"] for r in rows)
        lines.append(f"| {arm} | {nw:.2f} | {np_:.2f} | {w:.0f} | {dt:.0f} |")
    report = "\n".join(lines)
    if args.out:
        out = HERE / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / (out.stem + "_raw.json")).write_text(json.dumps(results, indent=1))
        out.write_text(report, encoding="utf-8")
        print(f"wrote {out}")
    print(report)


if __name__ == "__main__":
    main()