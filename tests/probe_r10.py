"""R10 probe: anchor resolution + message-range read over a finished run.

Hermetic: reads only a run's state snapshot + message index. No model, no GPU.
Expected: an anchor phrase inside a unit title resolves units, ranges read
chunks, and a no-anchor query closes the gate.
"""

import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/runs/shounen_adventure__a9504f29")
SEED = sys.argv[2] if len(sys.argv) > 2 else "soak_610"
SNAP = sorted(D.glob("turn_*"), key=lambda p: int(p.name.split("_")[1]))[-1] / "state_snapshot"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def docstore_nodes(path):
    """The serialized DocumentStore keeps nodes under 'docstore/data'."""
    loaded = load(path)
    if not isinstance(loaded, dict):
        return {}
    return loaded.get("docstore/data") or loaded.get("docs") or {}


def node_idx(node):
    if not node:
        return None
    try:
        return int(str(node).split("_")[0])
    except (ValueError, IndexError):
        return None


def unit_ranges():
    """All archival units: (name, src, start_idx, end_idx, entry) from events + arcs."""
    units = []
    for fname in ("events.json", "arcs.json"):
        p = SNAP / fname
        if not p.exists():
            continue
        data = load(p)
        if fname == "arcs.json":
            containers = [data.get("entries", data) if isinstance(data, dict) else {}]
        else:
            containers = [
                data[b] for b in ("scenes", "chapters", "beats", "offscreen")
                if isinstance(data.get(b), dict)
            ]
        for bucket in containers:
            for name, entry in bucket.items():
                if name.startswith("_") or not isinstance(entry, dict):
                    continue
                s = node_idx((entry.get("start") or {}).get("_message_node"))
                e = node_idx((entry.get("end") or {}).get("_message_node"))
                if s is None or e is None:
                    continue
                units.append((name, fname[:-5], s, e, entry))
    return units


_STOP = {"the", "a", "an", "of", "and", "at", "in", "to", "for", "on", "with", "during", "after", "before"}
_WORD = re.compile(r"[a-z0-9']+")


def _ngrams(text):
    """2-3 token phrases only: a unigram anchor ('trial') matches whole
    unrelated units, while a phrase ('ashen gate') is a real anchor."""
    toks = [t for t in _WORD.findall(text.casefold()) if len(t) >= 3]
    grams = set()
    for n in (2, 3):
        for i in range(len(toks) - n + 1):
            g = tuple(toks[i:i + n])
            if sum(t not in _STOP for t in g) >= 2:
                grams.add(g)
    return grams


def resolve(query, units):
    """Match when a phrase from the unit's name/title/aliases appears in the
    query: the anchor need only be a phrase inside a longer unit name."""
    qg = _ngrams(query)
    hits = []
    for name, src, s, e, entry in units:
        aliases = entry.get("aliases") or []
        if not isinstance(aliases, (list, tuple)):
            aliases = []
        hay = [name, entry.get("title"), entry.get("formal_name"), *aliases]
        unit_grams = set()
        for h in hay:
            if isinstance(h, str):
                unit_grams |= _ngrams(h)
        if unit_grams & qg:
            hits.append((name, src, s, e))
    return hits


def chunks_in_range(lo, hi):
    """Count verbatim/summary chunks across ALL per-turn index dirs (each
    turn's index is its own dir; cumulative coverage needs all of them)."""
    roots = sorted((D / "sandbox" / "user_data" / "history" / "soak_shounen_adventure" / SEED).glob("*/message_index/docstore.json"))
    raw = summary = 0
    seen: set[tuple[int, bool]] = set()
    for ds in roots:
        try:
            nodes = docstore_nodes(ds)
        except Exception:
            continue
        for node in nodes.values():
            if not isinstance(node, dict):
                continue
            meta = (node.get("__data__") or {}).get("metadata", {})
            if "message_idx" not in meta:
                continue
            i = meta.get("message_idx")
            if not isinstance(i, int) or not (lo <= i <= hi):
                continue
            key = (i, bool(meta.get("is_summary")))
            if key in seen:
                continue
            seen.add(key)
            if meta.get("is_summary"):
                summary += 1
            else:
                raw += 1
    return raw, summary


UNITS = unit_ranges()
print(f"archival units with ranges: {len(UNITS)}")
for q in (
    "the twins approach the Ashen Gate as the trial begins",
    "what happened during the Ember Trials",
    "Soren gritted his teeth and pushed forward",
):
    hits = resolve(q, UNITS)
    print(f"\nquery: {q!r}\n  matched units: {len(hits)} (gate {'OPEN' if len(hits) >= 2 else 'closed'})")
    for name, src, s, e in hits:
        raw, summ = chunks_in_range(min(s, e), max(s, e))
        print(f"  - {name!r} [{src}] range={min(s, e)}-{max(s, e)} chunks raw={raw} summary={summ}")