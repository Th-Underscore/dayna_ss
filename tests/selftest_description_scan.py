"""Hermetic checks for the description-scan candidate generator in the DSS.

Locks the three findings from the probe: content overlap finds pairs the token-subset gate
cannot, the sibling veto is what keeps the twins out (not a better metric), and the feature
is opt-in so an unvalidated gate cannot fire by default.
"""

import importlib
import json
import math
import sys
import types as _types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# parsing.py uses `from ...utils`, so build the package chain without executing the
# package __init__ files (they pull the whole engine) -- same bootstrap as mint_gate.
_ROOT_NAME = "_dss_root2"
for _name, _path in (
    (_ROOT_NAME, ROOT),
    (f"{_ROOT_NAME}.agents", ROOT / "agents"),
    (f"{_ROOT_NAME}.agents.data_summarizer", ROOT / "agents" / "data_summarizer"),
):
    if _name not in sys.modules:
        _m = _types.ModuleType(_name)
        _m.__path__ = [str(_path)]
        sys.modules[_name] = _m
parsing = importlib.import_module(f"{_ROOT_NAME}.agents.data_summarizer.parsing")

_description_candidates = parsing._description_candidates
_reciprocal_name_mention = parsing._reciprocal_name_mention

from example_fixtures import run_dir

FIXTURE = run_dir("shounen_adventure__56b797bb") / "turn_039" / "state_snapshot" / "characters.json"
fails = []


def chk(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        fails.append(label)


entries = json.loads(FIXTURE.read_text(encoding="utf-8"))["entries"]


def cands(name):
    return _description_candidates(entries, name, ["description"])


# --- the pair the token-subset gate cannot produce (no shared name token) ---
old_ash = dict(cands("Old Ash"))
chk("Old Ash proposes Orrel", "Orrel" in old_ash, str(old_ash))
chk("Orrel proposes Old Ash (symmetric)", "Old Ash" in dict(cands("Orrel")))
chk("the true duplicate is the top content candidate",
    list(dict(cands("Old Ash")))[0] == "Orrel", str(old_ash))
chk("the subset gate alone would have produced nothing here",
    parsing._reidentify_candidates(entries, "Old Ash") == [])

# --- the twins are vetoed, not merely ranked low ---
chk("the twins' descriptions do name each other",
    _reciprocal_name_mention("Soren Hakari", entries["Soren Hakari"]["description"],
                             "Kira Hakari", entries["Kira Hakari"]["description"]))
chk("Old Ash's description does not name Orrel",
    not _reciprocal_name_mention("Old Ash", entries["Old Ash"]["description"],
                                 "Orrel", entries["Orrel"]["description"]))
chk("Soren is absent from Kira's candidate list",
    "Soren Hakari" not in dict(cands("Kira Hakari")), str(dict(cands("Kira Hakari"))))
chk("Kira is absent from Soren's candidate list",
    "Kira Hakari" not in dict(cands("Soren Hakari")))
# --- the veto is load-bearing: with it disabled, the twins outrank the true duplicate ---
def _unvetoed_scan():
    out = []
    keys = [k for k in entries if isinstance(entries[k], dict)]
    idf = _idf_over(entries, ["description"])
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            s_ = parsing._identity_text(entries[a], ["description"]), parsing._identity_text(entries[b], ["description"])
            w_a, w_b = _weights(s_[0], idf), _weights(s_[1], idf)
            if w_a and w_b:
                num = sum(c * w_b.get(t, 0) * idf[t] ** 2 for t, c in w_a.items())
                da = sum((c * idf[t]) ** 2 for t, c in w_a.items()) ** 0.5
                db = sum((c * idf[t]) ** 2 for t, c in w_b.items()) ** 0.5
                out.append((frozenset((a, b)), num / (da * db)))
    return sorted(out, key=lambda kv: -kv[1])


def _weights(text, idf):
    w = {}
    for t in parsing._identity_tokens(text):
        w[t] = w.get(t, 0) + 1
    return w


def _idf_over(roster, fields):
    df = {}
    for k, v in roster.items():
        if not isinstance(v, dict):
            continue
        for t in set(parsing._identity_tokens(parsing._identity_text(v, fields))):
            df[t] = df.get(t, 0) + 1
    n = float(len(roster))
    return {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}


ranked = _unvetoed_scan()
chk("with the veto off the twins would still be a candidate",
    any(p == frozenset(("Soren Hakari", "Kira Hakari")) for p, _ in ranked[:4]),
    str(ranked[:3]))
chk("the true duplicate outranks the twins on the real roster",
    [p for p, _ in ranked].index(frozenset(("Old Ash", "Orrel"))) <
    [p for p, _ in ranked].index(frozenset(("Soren Hakari", "Kira Hakari"))))
chk("no unvetoed pair outranks the duplicate on this roster",
    ranked[0][0] == frozenset(("Old Ash", "Orrel")), str(ranked[0]))

# --- robustness ---
chk("an unknown entry name yields nothing", cands("Nobody Here") == [])
chk("a one-entry roster yields nothing",
    _description_candidates({"Solo": {"description": "alone"}}, "Solo", ["description"]) == [])
chk("underscore keys never surface as candidates",
    all(not k.startswith("_") for k in dict(cands("Old Ash"))))
chk("empty identity fields yield nothing",
    _description_candidates(entries, "Old Ash", []) == [])
chk("a non-dict entry yields nothing",
    _description_candidates({"A": "text", "B": "text"}, "A", ["description"]) == [])

# --- the opt-in default and the schema declaration ---
src = (ROOT / "agents" / "data_summarizer" / "reidentify.py").read_text(encoding="utf-8")
chk("the scan reads its enable flag from config",
    'config.get("reidentify_description_scan", False)' in src)
chk("identity_fields is schema-read, not hardcoded in the mixin",
    '"identity_fields"' in src and "DESCRIPTION_SCAN_DEFAULT_FIELDS" in src)
schema = json.loads((ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json")
                    .read_text(encoding="utf-8"))
defs = schema.get("definitions", schema)
chk("all three entity maps declare identity_fields",
    all(defs[k]["defaults"].get("identity_fields") == ["description"]
        for k in ("CharacterMap", "GroupMap", "ElementMap") if k in defs))

# --- the mixin wiring, driven rather than grepped -------------------------------
# The bug class this covers: a call site that reads the keys wrongly (the first version of
# scan() never passed them, so the veto silently never fired). Drive the real method.
import importlib as _ilu

_ri = _ilu.import_module(f"{_ROOT_NAME}.agents.data_summarizer.reidentify")
_turn = _ilu.import_module(f"{_ROOT_NAME}.agents.data_summarizer.turn")


class _StubCfg:
    def __init__(self, cfg):
        self.config = cfg


class _StubSummarizer(_StubCfg):
    pass


def _candidate_set(roster, flag, fields=None):
    turn = _turn.DataTurn(
        summarizer=_StubSummarizer({"reidentify_description_scan": flag}),
        exchange=("", ""), custom_state={}, history_path=None, schema_parser=None,
        all_subjects_data={}, phase_manager=None,
    )
    obj = _ri.Reidentify(
        turn,
        prompts=None,
        get_effective_setting=lambda data, cls, key: (fields if fields is not None else None),
    )
    return obj._reidentify_candidate_set(roster, None, "Old Ash")


chk("flag off returns only the subset candidates",
    _candidate_set(entries, False)[0] == [] and _candidate_set(entries, False)[1] == {})
names, scores = _candidate_set(entries, True, ["description"])
chk("flag on adds exactly one content candidate", names == ["Orrel"] and "Orrel" in scores, str((names, scores)))
chk("the scan contributes no second gate call", len([k for k in names if k in scores]) == 1, str(names))
chk("the content candidate carries its score", scores.get("Orrel", 0) > 0.5, str(scores))
chk("flag on with no schema declaration still resolves",
    _candidate_set(entries, True, None)[1].get("Orrel", 0) > 0.5)
chk("flag on with a string field (not a list) still resolves",
    _candidate_set(entries, True, "description")[1].get("Orrel", 0) > 0.5)

print()
print("ALL GREEN" if not fails else f"{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
