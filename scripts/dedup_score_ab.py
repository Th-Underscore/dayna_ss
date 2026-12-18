"""Offline A/B of description-similarity scorers for the duplicate-entity scan.

compares three scorers over finished runs' rosters:
  idf     - IDF-weighted cosine with the parsed stopword list (what parsing.py does)
  mpnet   - semantic cosine over all-mpnet-base-v2 embeddings (CPU)
  both    - min-max normalised sum of the two

The duplicate scan proposes candidates only; the reidentify gate arbitrates identity. So
the question this probe answers is not "is the score right" but "does the scorer rank the
true duplicate pair at position 1, and does it rank sibling pairs below it". Each scorer is
reported per run as score, rank of the true duplicate, and the margin to the runner-up.

A wide margin is what permits max_candidates=1; a narrow one either needs a second slot or
suppresses the pair. Sibling pairs (the Hakari twins by premise) are the false-positive
class the reciprocal-name-mention veto exists for, so their scores are reported separately
rather than mixed into the ranking.

Usage:
  python3 scripts/dedup_score_ab.py [runs_dir] [--subject characters|elements|groups]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

DEFAULT_IDENTITY_STOP = frozenset({
    "applicant", "academy", "forge", "trial", "ring", "gate", "ember", "annex", "examiner",
    "warden", "hearth", "lamp", "seen", "fire", "form",
})

TRUE_DUPLICATE = (("old ash", "orrel"),)
SIBLING_HINT = "hakari"


def identity_text(entry: dict, fields: list) -> str:
    """Concatenate an entry's declared identity fields; dict/list fields contribute values."""
    if not isinstance(entry, dict):
        return ""
    parts = []
    for f in fields:
        v = entry.get(f)
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            parts.append(" ".join(str(x) for x in v.values() if isinstance(v, str)))
        elif isinstance(v, list):
            parts.append(" ".join(str(x) for x in v if isinstance(v, str)))
    return " ".join(p for p in parts if p)


def identity_tokens(text: str, stop: frozenset) -> list:
    return [t for t in re.findall(r"[a-z][a-z\-']+", str(text).lower()) if t not in stop]


def load_roster(run_dir: Path, turn: int, subject: str, fields: list, stop) -> dict:
    """The snapshot roster: non-underscore dict entries with at least one identity text."""
    f = run_dir / f"turn_{turn:03d}" / "state_snapshot" / f"{subject}.json"
    if not f.is_file():
        return {}
    try:
        entries = json.loads(f.read_text()).get("entries", {})
    except Exception:
        return {}
    out = {}
    for k, v in entries.items():
        if not isinstance(k, str) or k.startswith("_") or not isinstance(v, dict):
            continue
        t = identity_text(v, fields)
        if t:
            out[k] = t
    return out


def idf_cosine_matrix(keys: list, texts: dict, stop) -> dict:
    """Pairwise IDF-weighted cosine, computed once per roster over its own vocabulary."""
    n = float(len(keys))
    df: dict[str, int] = {}
    for k in keys:
        for t in set(identity_tokens(texts[k], stop)):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}

    def cos(a: str, b: str) -> float:
        wa, wb = {}, {}
        for t in identity_tokens(a, stop):
            wa[t] = wa.get(t, 0) + 1
        for t in identity_tokens(b, stop):
            wb[t] = wb.get(t, 0) + 1
        w = idf.get
        dot = sum(c * wb.get(t, 0) * w(t, 0.0) ** 2 for t, c in wa.items())
        na = math.sqrt(sum((c * w(t, 0.0)) ** 2 for t, c in wa.items()))
        nb = math.sqrt(sum((c * w(t, 0.0)) ** 2 for t, c in wb.items()))
        return dot / (na * nb) if na and nb else 0.0

    return {(a, b): cos(texts[a], texts[b]) for i, a in enumerate(keys) for b in keys[i:] if a != b}


def combine(pairs: list) -> dict:
    """Min-max normalise each scorer's pair set, then sum, so neither scale dominates."""
    combined = {}
    for scorer, matrix in pairs:
        if not matrix:
            continue
        lo, hi = min(matrix.values()), max(matrix.values())
        span = hi - lo or 1.0
        for key, v in matrix.items():
            combined[key] = combined.get(key, 0.0) + (v - lo) / span
    return combined


def top_partners(matrix: dict, entry: str, k: int) -> list:
    rows = sorted(((v, a if a != entry else b) for (a, b), v in matrix.items()
                   if a == entry or b == entry), reverse=True)
    return rows[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", nargs="?", default="runs",
                    help="directory of run dirs (default: benchmarks/runs)")
    ap.add_argument("--subject", default="characters",
                    choices=["characters", "elements", "groups"])
    ap.add_argument("--fields", default=None,
                    help="comma-separated identity fields (default: subject's declared set)")
    ap.add_argument("--top", type=int, default=3, help="partners listed per entry")
    ap.add_argument("--no-stopwords", action="store_true",
                    help="ablate _IDENTITY_STOPWORDS from the idf scorer")
    args = ap.parse_args()

    stop = frozenset() if args.no_stopwords else DEFAULT_IDENTITY_STOP
    args = ap.parse_args()

    default_fields = {
        "characters": ["description", "biography"],
        "elements": ["description"],
        "groups": ["description"],
    }
    fields = (args.fields.split(",") if args.fields else default_fields[args.subject])

    runs = sorted(p for p in Path(args.runs_dir).iterdir() if p.is_dir())
    if not runs:
        print(f"no run dirs under {args.runs_dir}")
        return

    embedder = None
    try:
        from sentence_transformers import SentenceTransformer
        print("loading all-mpnet-base-v2 on CPU...")
        embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    except Exception as e:
        print(f"embedder unavailable ({type(e).__name__}); comparing idf only")

    scored = 0
    for run in runs:
        turns = sorted(p.parent.name for p in run.glob("turn_*/state_snapshot")
                       if (p / f"{args.subject}.json").is_file())
        if not turns:
            continue
        turn = int(turns[-1].split("_")[1])
        texts = load_roster(run, turn, args.subject, fields, stop)
        keys = list(texts)
        if len(keys) < 2:
            continue
        scored += 1

        idf_m = idf_cosine_matrix(keys, texts, stop)
        matrices = [("idf", idf_m)]
        if embedder is not None:
            emb = embedder.encode([texts[k] for k in keys], normalize_embeddings=True)
            sim = emb @ emb.T
            mp_m = {(keys[i], keys[j]): float(sim[i][j])
                    for i in range(len(keys)) for j in range(i + 1, len(keys))}
            matrices.append(("mpnet", mp_m))
        matrices.append(("both", combine(matrices)))

        has_dup = any(all(any(tok in k.lower() for k in keys) for tok in pair)
                      for pair in TRUE_DUPLICATE)
        print(f"\n=== {run.name} t{turn} — {args.subject} roster {len(keys)}"
              f"{'  [true duplicate pair present]' if has_dup else ''} ===")
        for name, m in matrices:
            print(f"  --- {name}")
            for k in keys:
                rows = top_partners(m, k, args.top)
                label = " | ".join(f"{s:.4f} {p[:26]!r}" for s, p in rows)
                print(f"    {k[:30]!r:34s} {label}")

    print(f"\n{scored} rosters scored from {len(runs)} run dirs")


if __name__ == "__main__":
    main()