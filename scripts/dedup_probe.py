"""Offline probe: can a description-near-duplicate scan find duplicate entities?

Answers quality_enhancements.md 3.7 question 2 with no LLM and no soak. Two entities that
are one being carry overlapping descriptions; two entities that merely resemble each other
(the Hakari twins, by premise) share structure but not specifics. The probe measures whether
a similarity score separates those two cases on real run data, and reports the margin rather
than a pass/fail.
"""

import argparse
import difflib
import json
import math
import re
from run_paths import RUNS_ROOT, resolve_run
from pathlib import Path

# Generic role words that any two characters in the same scene may share. Deliberately not a
# stopword list: these are words the roster shares, so IDF handles them -- this list is only
# the words that carry no identity information even when rare.
IDENTITY_STOP = {
    "applicant", "academy", "forge", "trial", "ring", "gate", "ember", "annex",
    "examiner", "warden", "hearth", "lamp", "seen", "fire", "form",
}


def identity_text(entry: dict, fields: list) -> str:
    """Concatenate the declared identity fields; dict-shaped fields contribute their values."""
    if not isinstance(entry, dict):
        return ""
    parts = []
    for f in fields:
        v = entry.get(f)
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            parts.append(" ".join(str(x) for x in v.values() if isinstance(x, str)))
        elif isinstance(v, list):
            parts.append(" ".join(str(x) for x in v if isinstance(x, str)))
    return " ".join(p for p in parts if p)


def tokens(text: str) -> list:
    return [t for t in re.findall(r"[a-z][a-z\-']+", text.lower()) if t not in IDENTITY_STOP]


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def idf_cosine(a: list, b: list, idf: dict) -> float:
    """Cosine over IDF-weighted term frequencies, so shared scaffolding words count little."""
    ta, tb = {}, {}
    for t in a:
        ta[t] = ta.get(t, 0) + 1
    for t in b:
        tb[t] = tb.get(t, 0) + 1
    if not ta or not tb:
        return 0.0
    dot = sum(ta[t] * tb.get(t, 0) * idf.get(t, 0.0) ** 2 for t in ta)
    na = math.sqrt(sum((ta[t] * idf.get(t, 0.0)) ** 2 for t in ta))
    nb = math.sqrt(sum((tb[t] * idf.get(t, 0.0)) ** 2 for t in tb))
    return dot / (na * nb) if na and nb else 0.0

def similarity(a: str, b: str, idf: dict = None, a_key: str = "", b_key: str = "") -> dict:
    ta, tb = tokens(a), tokens(b)
    sa, sb = set(ta), set(tb)
    return {
        "jaccard": jaccard(sa, sb),
        "idf_cosine": idf_cosine(ta, tb, idf or {}),
        "ratio": difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio(),
        "shared": sorted(sa & sb),
        "sibling_veto": reciprocal_name_mention(a_key, a, b_key, b),
    }


def name_tokens(key: str) -> set:
    """Name tokens of an entry key, dropping the fillers a descriptive clause is made of."""
    drop = {"the", "a", "an", "of", "in", "at", "with", "who", "figure", "man", "woman",
            "presence", "bulk", "hooded", "old", "new", "first", "second", "third"}
    return {t for t in re.findall(r"[a-z][a-z\-']+", key.lower()) if t not in drop}


def reciprocal_name_mention(a_key: str, a_text: str, b_key: str, b_text: str) -> bool:
    """True when each entry's description names the other -- the sibling/twin signature.

    Two people who are distinct but closely related have descriptions that name each other;
    two entries that are one being do not (the duplicate's description never invents the other
    key). This is the highest-cost false positive class, because merging the twins destroys
    the premise of the story, so it is worth a dedicated deterministic signal rather than a
    similarity threshold.
    """
    na, nb = name_tokens(a_key), name_tokens(b_key)
    if not na or not nb:
        return False
    ta, tb = set(tokens(a_text)), set(tokens(b_text))
    return nb <= ta and na <= tb


def build_idf(roster: dict, fields: list) -> dict:
    """IDF over this roster's identity texts, so words every character shares lose weight."""
    texts = [identity_text(e, fields) for e in roster.values() if isinstance(e, dict)]
    df = {}
    for t in texts:
        for tok in set(tokens(t)):
            df[tok] = df.get(tok, 0) + 1
    n = max(len(texts), 1)
    return {tok: math.log(n / (1 + c)) + 1.0 for tok, c in df.items()}


def scan(roster: dict, fields: list, threshold: float, metric: str = "idf_cosine") -> list:
    """All entry pairs whose similarity clears the threshold, strongest first."""
    named = {k: v for k, v in roster.items() if isinstance(v, dict) and not k.startswith("_")}
    idf = build_idf(named, fields)
    texts = {k: identity_text(v, fields) for k, v in named.items()}
    keys = sorted(texts)
    pairs = []
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            s = similarity(texts[ka], texts[kb], idf, ka, kb)
            if s[metric] >= threshold:
                pairs.append({
                    "a": ka, "b": kb, "score": round(s[metric], 4),
                    "shared": s["shared"], "jaccard": round(s["jaccard"], 4),
                    "sibling_veto": s["sibling_veto"],
                })
    pairs.sort(key=lambda p: -p["score"])
    return pairs


def load_entries(run_dir: str, subject: str, turn: str = None) -> tuple:
    """Latest turn's entry map for a subject, plus the turn it came from."""
    base = Path(run_dir)
    snaps = sorted(base.glob(f"turn_*/state_snapshot/{subject}.json"))
    if not snaps:
        raise SystemExit(f"no {subject}.json under {run_dir}")
    pick = snaps[-1] if turn is None else next((s for s in snaps if turn in str(s)), snaps[-1])
    data = json.loads(pick.read_text(encoding="utf-8"))
    entries = data.get("entries", data)
    return (entries if isinstance(entries, dict) else {}), pick


def sweep(entries: dict, fields: list, dupes: list, lo=0.20, hi=0.95, step=0.05) -> list:
    """For each threshold, which known pairs fire and what the best non-pair scores."""
    named = {k: v for k, v in entries.items() if isinstance(v, dict) and not k.startswith("_")}
    idf = build_idf(named, fields)
    texts = {k: identity_text(v, fields) for k, v in named.items()}
    keys = sorted(texts)
    known = {frozenset((a, b)) for a, b in dupes}
    scored = []
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            s = similarity(texts[ka], texts[kb], idf)
            scored.append((frozenset((ka, kb)), s["idf_cosine"], s["jaccard"]))
    rows = []
    t = lo
    while t <= hi + 1e-9:
        fired = [p for p in scored if p[1] >= t]
        tp = [p for p in fired if p[0] in known]
        fp = [p for p in fired if p[0] not in known]
        rows.append({
            "threshold": round(t, 2), "fired": len(fired),
            "true_positives": len(tp), "false_positives": len(fp),
            "fp_names": sorted("|".join(sorted(p[0])) for p in fp),
        })
        t += step
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="run directory (repeatable)")
    ap.add_argument("--subject", default="characters")
    ap.add_argument("--turn", default=None)
    ap.add_argument("--fields", default="description,biography,traits")
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--dupe", action="append", default=[], help="known duplicate as 'A|B'")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--show", type=int, default=6, help="top-N shared-token lists to print")
    args = ap.parse_args()

    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    dupes = [tuple(d.split("|", 1)) for d in args.dupe]

    if not args.run and not args.synth:
        ap.error("give --run and/or --synth")

    for run in (resolve_run(r) for r in args.run):
        try:
            entries, src = load_entries(run, args.subject, args.turn)
        except SystemExit as e:
            print(f"[{Path(run).name}] {e}")
            continue
        named = {k: v for k, v in entries.items() if isinstance(v, dict) and not k.startswith("_")}
        print(f"\n=== {Path(run).name} :: {src} ===")
        print(f"    {len(named)} entries, fields={fields}")
        if not named:
            continue
        idf = build_idf(named, fields)
        rows = []
        keys = sorted(named)
        for i, ka in enumerate(keys):
            for kb in keys[i + 1:]:
                s = similarity(identity_text(named[ka], fields), identity_text(named[kb], fields), idf, ka, kb)
                rows.append((s["idf_cosine"], s["jaccard"], s["ratio"], ka, kb, s["shared"], s["sibling_veto"]))
        rows.sort(reverse=True)
        if args.sweep:
            print("    thr   fired  TP  FP   false-positive pairs")
            for r in sweep(entries, fields, dupes):
                print(f"    {r['threshold']:<5} {r['fired']:>6} {r['true_positives']:>3} {r['false_positives']:>3}   {', '.join(r['fp_names'][:3])}")
        print(f"\n    top {args.show} pairs by idf_cosine (dup pairs marked *):")
        for cosine, jac, rat, ka, kb, shared, veto in rows[: args.show]:
            mark = "*" if frozenset((ka, kb)) in {frozenset(d) for d in dupes} else " "
            vmark = " [sibling]" if veto else ""
            print(f"    {mark} {cosine:5.3f} (jac {jac:4.2f} ratio {rat:4.2f}) {ka} <-> {kb}{vmark}")
            print(f"        shared: {', '.join(shared[:14])}")

    if args.synth:
        entries, dupes = synthetic_roster()
        print(f"\n=== SYNTHETIC (known duplicates, twins as the hard negative) ===")
        print(f"    {len(entries)} entries, {len(dupes)} duplicate pairs declared")
        _idf = build_idf(entries, fields)
        _rows = []
        _keys = sorted(entries)
        for _i, _ka in enumerate(_keys):
            for _kb in _keys[_i + 1:]:
                _sc = similarity(identity_text(entries[_ka], fields), identity_text(entries[_kb], fields), _idf, _ka, _kb)
                _rows.append((_sc["idf_cosine"], _sc["jaccard"], _sc["ratio"], _ka, _kb, _sc["shared"], _sc["sibling_veto"]))
        _rows.sort(key=lambda r: -r[0])
        _known = {frozenset(d) for d in dupes}
        for _cos, _jac, _rat, _ka, _kb, _sh, _veto in _rows[: args.show]:
            _dup = frozenset((_ka, _kb)) in _known
            print(f"    {'*' if _dup else ' '} {_cos:5.3f} (jac {_jac:4.2f} ratio {_rat:4.2f}) {_ka} <-> {_kb}"
                  f"{' [sibling-veto]' if _veto else ''}")
        _dup_scores = [r[0] for r in _rows if frozenset((r[3], r[4])) in _known]
        _sib = [r for r in _rows if r[6]]
        if _dup_scores and _sib:
            _worst = min(_dup_scores)
            _best_sib = max(r[0] for r in _sib)
            print(f"\n    weakest duplicate {_worst:.3f} vs strongest sibling-vetoed {_best_sib:.3f} "
                  f"-> margin {_worst - _best_sib:+.3f}")
            print("    " + ("NOT separable by threshold" if _best_sib > _worst
                              else "separable by threshold") + " (veto handles the twins either way)")



def synthetic_roster() -> tuple:
    """A hand-authored roster whose duplicates are known, so recall and false positives are
    both measurable. The twin pair is written the way the Hakari twins actually are: parallel
    construction, shared physical detail, each naming the other. It is the hard negative."""
    cast = {
        # duplicate pair 1: a descriptive label minted before the reveal, then the canonical entry
        "Old Ash": ("An elderly man who blocks the road at the Trial Ring in a Warden's coat with "
                    "red thread at the cuff. He speaks in grunts and demands a swear on the hearth-lamp."),
        "Master Orrel Vance": ("An elderly man who keeps the Ember Annex, wearing a dark coat with red "
                               "thread at the cuff. He speaks in grunts and demands a swear on the hearth-lamp."),
        # duplicate pair 2: a presence minted under a clause, later named
        "the hooded figure": ("A broad-shouldered figure in a hooded grey cloak who watches the gate "
                              "with mismatched amber eyes and never speaks aloud."),
        "Warden Crowe": ("A broad-shouldered woman in a grey hooded cloak with mismatched amber eyes, "
                         "authoritative and silent, who watches the Ash gate."),
        # duplicate pair 3: partial restatement of an existing name (the measured s625 residue)
        "Master Orrel Vance ": ("The keeper of the Ember Annex, an elderly man with a grey coat, red "
                               "thread at the cuff, and a grunt for a voice."),
        # the hard negative: twins, parallel by premise, each naming the other
        "Soren Hakari": ("Older of the Hakari twins by four minutes; a stubborn, blunt sixteen-year-old "
                         "from Sedge Isle whose Ember has never lit, sharing every sensation with Kira."),
        "Kira Hakari": ("Younger of the Hakari twins by four minutes; an observant, sharp-eyed sixteen-year-old "
                        "from Sedge Isle whose Ember is likewise unlit, sharing every sensation with Soren."),
    }
    filler = {
        "Bran Gale": "A male applicant with iron-studded knuckle-wraps who narrates his fights aloud at the rail.",
        "Mirelle Teague": "A young applicant who stands at the rail beside Bran Gale and watches silently.",
        "Tob Ferren": "A ledger-keeper at the Ember Annex who logs every Form by date and burn cost.",
        "the Examiner": "A thin-lipped academy examiner who watches applicants' wrists for lit Embers.",
        "Isolde Hakari": "The twins' mother, who warned them to hide their ember-stone beneath their shirts.",
        "Hesper Lowe": "A lit-Ember intake officer with chalk-dusted cuffs and a crooked door of a smile.",
    }
    entries = {}
    for name, desc in list(cast.items()) + list(filler.items()):
        entries[name.strip()] = {"description": desc, "biography": "", "traits": {}}
    dupes = [("Old Ash", "Master Orrel Vance"), ("the hooded figure", "Warden Crowe")]
    return entries, dupes

if __name__ == "__main__":
    main()
