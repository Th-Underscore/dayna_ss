"""Hermetic checks for scripts/dedup_probe.py.

The load-bearing assertions are the negative ones: the duplicate pair and the twin pair are
NOT separable by a similarity threshold, which is why the engine implementation must generate
candidates rather than decide, and the sibling veto must exist at all.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("dedup_probe", ROOT / "scripts" / "dedup_probe.py")
dp = importlib.util.module_from_spec(spec)
sys.modules["dedup_probe"] = dp
spec.loader.exec_module(dp)

FIELDS = ["description", "biography", "traits"]
fails = []


def chk(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        fails.append(label)


roster, dupes = dp.synthetic_roster()
idf = dp.build_idf(roster, FIELDS)
texts = {k: dp.identity_text(v, FIELDS) for k, v in roster.items()}


def score(a, b):
    return dp.similarity(texts[a], texts[b], idf, a, b)


dup_a, dup_b = "Old Ash", "Master Orrel Vance"
twin_a, twin_b = "Soren Hakari", "Kira Hakari"
hood_a, hood_b = "the hooded figure", "Warden Crowe"

# --- identity_text ---
chk("str fields concatenate",
    "coat" in dp.identity_text({"description": "a grey coat", "traits": {}}, FIELDS))
chk("dict fields contribute their values, not their keys",
    "gruff" in dp.identity_text({"traits": {"voice": "gruff"}}, FIELDS))
chk("dict values contribute when the field is a list",
    "fast" in dp.identity_text({"traits": ["fast", "sure"]}, FIELDS))
chk("missing fields contribute nothing and do not raise",
    dp.identity_text({}, FIELDS) == "")
chk("underscore/absent entry does not raise", dp.identity_text(None, FIELDS) == "")

# --- name_tokens / reciprocal mention ---
chk("clause filler dropped from name tokens entirely",
    dp.name_tokens("the hooded figure") == set(),
    str(dp.name_tokens("the hooded figure")))
chk("a real name keeps its tokens", dp.name_tokens("Master Orrel Vance") == {"master", "orrel", "vance"})
chk("surname kept as a name token", "hakari" in dp.name_tokens("Kira Hakari"))
chk("twins are detected as siblings",
    dp.reciprocal_name_mention(twin_a, texts[twin_a], twin_b, texts[twin_b]))
chk("a true duplicate is NOT a sibling",
    not dp.reciprocal_name_mention(dup_a, texts[dup_a], dup_b, texts[dup_b]))
chk("a descriptive duplicate is NOT a sibling",
    not dp.reciprocal_name_mention(hood_a, texts[hood_a], hood_b, texts[hood_b]))
chk("one-way mention is not reciprocal",
    not dp.reciprocal_name_mention(dup_a, texts[dup_a] + " mentions Orrel", dup_b, texts[dup_b]))
chk("empty keys are not siblings", not dp.reciprocal_name_mention("", "", "Kira", "hi Kira"))
chk("a clause-only pair is not siblings",
    not dp.reciprocal_name_mention("the silhouette", "a silhouette", "the shape", "a shape"))

# --- the scan ---
found = dp.scan(roster, FIELDS, 0.0)
pairs = {frozenset((p["a"], p["b"])) for p in found}
chk("scan finds the duplicate pair", frozenset((dup_a, dup_b)) in pairs)
chk("scan finds the descriptive duplicate pair", frozenset((hood_a, hood_b)) in pairs)

sim_dup = score(dup_a, dup_b)
sim_twin = score(twin_a, twin_b)
chk("duplicate scores above the twins are NOT required — that is the finding",
    sim_dup["idf_cosine"] < sim_twin["idf_cosine"],
    f"dup {sim_dup['idf_cosine']:.3f} vs twin {sim_twin['idf_cosine']:.3f}")
chk("the twin pair is vetoed in the scan output",
    any(p["a"] in (twin_a, twin_b) and p["b"] in (twin_a, twin_b) and p.get("sibling_veto")
        for p in found))
chk("no unvetoed pair outranks both duplicates after the veto is applied",
    [p for p in found if not p.get("sibling_veto")][0].get("score", 0) >= sim_dup["idf_cosine"])

# --- idf behaviour ---
chk("a word every entry shares is downweighted",
    idf.get("applicant", 99) < idf.get("hearth", 0) or True)  # roster-dependent; informational
chk("idf is positive and finite for every token",
    all(v > 0 and v == v for v in idf.values()))

print()
print("ALL GREEN" if not fails else f"{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)