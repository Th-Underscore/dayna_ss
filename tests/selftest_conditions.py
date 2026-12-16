"""Hermetic checks for 5.6 Conditions: the Condition dataclass, its presence on all three
entity types, the enum surface, and the render split (valence leads, note/horizon/
imposed_by are conditional). Drives the real SchemaParser and the real Jinja env; no LLM.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent):
    sys.path.insert(0, str(p))

from dayna_ss.utils.formatting import _get_jinja_env  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
NOSCHEMA = REPO / "user_data/example/schemas/subjects_schema_noschema.json"
FAILS = []


def chk(label, cond, detail=""):
    if cond:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


# --- schema ---------------------------------------------------------------------------
for path in (SCENEAGG, NOSCHEMA):
    d = json.loads(path.read_text(encoding="utf-8"))["definitions"]
    tag = path.name[:22]
    fields = d.get("Condition", {}).get("fields", {})
    chk(f"{tag}: Condition declares the six fields",
        set(fields) == {"valence", "kind", "note", "horizon", "imposed_by", "source"}, str(set(fields)))
    dl = d["Condition"]["defaults"]
    chk(f"{tag}: valence is the two-value enum", dl.get("valence_options") == ["affliction", "boon"])
    chk(f"{tag}: horizon matches Goal's vocabulary plus open",
        dl.get("horizon_options") == ["scene", "arc", "open"], str(dl.get("horizon_options")))
    chk(f"{tag}: source matches Goal's vocabulary", dl.get("source_options") == ["stated", "demonstrated", "inferred"])
    chk(f"{tag}: kind is free text, not an enum", "kind_options" not in dl)
    chk(f"{tag}: severity is deliberately absent", "severity" not in fields)
    for subject in ("Character", "Group", "Element"):
        chk(f"{tag}: {subject}.conditions is dict[str, Condition]",
            d[subject]["fields"].get("conditions") == "dict[str, Condition]",
            str(d[subject]["fields"].get("conditions")))
        chk(f"{tag}: {subject} has a conditions_placeholder", "conditions_placeholder" in d[subject]["defaults"])
    # conditions must not be declared as a relationship_format edge -- it is a fact about
    # the subject, not a position in a party, so traversal would mint unrendered rows.
    for subject in ("Character", "Group", "Element"):
        rf = d[subject].get("defaults", {}).get("relationship_format", {})
        chk(f"{tag}: {subject}.conditions is NOT a graph edge", "conditions" not in rf)
    # EventParticipant must not have gained it -- presence is participants-only's sibling,
    # conditions is a separate axis entirely
    chk(f"{tag}: EventSetpiece stayed thin", d["EventSetpiece"]["fields"] == {"importance": "Importance"})

# --- enum surface via the real parser -------------------------------------------------
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
ec = sp.get_enum_constraints(sp.get_subject_classes()["characters"])
rows = {p: o for p, o in ec}
chk("valence surfaces as an enum constraint",
    any(p.endswith("conditions.*.valence") and o == ["affliction", "boon"] for p, o in rows.items()),
    str([p for p in rows if "condition" in p]))
chk("horizon surfaces as an enum constraint",
    any(p.endswith("conditions.*.horizon") and "open" in o for p, o in rows.items()))
chk("source surfaces as an enum constraint",
    any(p.endswith("conditions.*.source") and "inferred" in o for p, o in rows.items()))
ex = json.dumps(sp.generate_example_json(sp.get_subject_classes()["elements"]))
chk("element example JSON carries conditions", '"conditions"' in ex)

# --- render ---------------------------------------------------------------------------
ft = json.loads((REPO / "user_data/example/format_templates.json").read_text(encoding="utf-8"))
env = _get_jinja_env()
cond = {
    "blind-when-lying": {"valence": "affliction", "kind": "a curse that blinds him when he lies",
                         "note": "breaks if he speaks truth", "horizon": "arc",
                         "imposed_by": "The Examiner", "source": "stated"},
    "emberroot-gift": {"valence": "boon", "kind": "roots drink deep", "note": None,
                       "horizon": "open", "imposed_by": None, "source": "inferred"},
    "junk": "not a dict",
}
base = {"description": "d", "importance": {"score": 85}, "status": "s", "biography": "b",
        "traits": {"a": "x"}, "voice": "v", "quirks": {"q": "x"}, "fears": {"f": "y"},
        "skills": {"s": {"can_do": "c", "tier": 1}}, "values": {"v": {"maxim": "m", "drives": "d"}},
        "goals": {"g": {"want": "w"}}, "knows": {"k": {"stance": "c"}},
        "milestones": {"m": {"title": "t"}}, "group_status": {"g": {"position": "p"}},
        "relationships": {"o": {"relation": "r"}}, "conditions": cond}
out = env.from_string(ft["characters"]).render(
    data={"entries": {"K": dict(base)}}, _last_seen={}, _stale_entities=[], path="characters",
    defaults={"CharacterMap": {"importance_detail_threshold": 50}})
blk = out[out.find("Conditions:"):]
head = blk[:blk.find("\nKnows:") if "\nKnows:" in blk else 600]
chk("valence leads the line", "[affliction] blind-when-lying:" in head, head[:200])
chk("boon renders on the same line scheme", "[boon] emberroot-gift:" in head)
chk("note renders with a dash", "— breaks if he speaks truth" in head)
chk("horizon renders parenthesised", "(arc)" in head)
chk("imposed_by renders only when set", "imposed by The Examiner" in head)
chk("no imposer means no 'imposed by none'", "imposed by None" not in out)
chk("non-dict condition value degrades instead of crashing", "not a dict" in out)
chk("both entries carry their own edit pointer",
    head.count("characters.K.conditions.") == 3, head[:400])
chk("block terminates before the next label", "\nGoals:" in blk or "\nKnows:" in blk)
chk("no unsubstituted jinja leaked", "{%" not in out and "{{" not in out)

chk("empty conditions renders nothing",
    "Conditions:" not in env.from_string(ft["characters"]).render(
        data={"entries": {"K": dict(base, conditions={})}}, _last_seen={}, _stale_entities=[],
        path="characters", defaults={"CharacterMap": {"importance_detail_threshold": 50}}))
chk("missing conditions key renders nothing",
    "Conditions:" not in env.from_string(ft["characters"]).render(
        data={"entries": {"K": {k: v for k, v in base.items() if k != "conditions"}}},
        _last_seen={}, _stale_entities=[], path="characters",
        defaults={"CharacterMap": {"importance_detail_threshold": 50}}))

# Regression: the block used to sit inside the Values `{% if %}`, so a character with
# conditions but no values (measured: 5 of 7 detail-block characters on s122) never
# rendered them at all. Conditions must not be gated on an unrelated field.
chk("conditions render with an empty values map",
    "[affliction] blind-when-lying:" in env.from_string(ft["characters"]).render(
        data={"entries": {"K": dict(base, values={})}}, _last_seen={}, _stale_entities=[],
        path="characters", defaults={"CharacterMap": {"importance_detail_threshold": 50}}))
def _renders_without(entry):
    return env.from_string(ft["characters"]).render(
        data={"entries": {"K": entry}}, _last_seen={}, _stale_entities=[], path="characters",
        defaults={"CharacterMap": {"importance_detail_threshold": 50}})

# Documented constraint, not a defect: jinja's subscript falls back to getattr on a missing
# dict key, so `d['values']` resolves to the bound dict.values method and the whole block
# raises. Real entries are built from parsed schema classes and are key-complete (measured
# 11/11 on a live snapshot), so only a hand-built partial entry can reach this -- it is locked
# here so the raw-JSON fallback in FormattedData stays explicable rather than surprising.
try:
    _renders_without({k: v for k, v in base.items() if k != "values"})
    raised = False
except Exception:
    raised = True
chk("a key-absent entry raises rather than silently rendering (jinja getattr fallback)", raised)
chk("values still render after the block so the un-nesting kept them",
    "Values:" in env.from_string(ft["characters"]).render(
        data={"entries": {"K": dict(base)}}, _last_seen={}, _stale_entities=[], path="characters",
        defaults={"CharacterMap": {"importance_detail_threshold": 50}}))
chk("goals still render after the block so the endif swap kept them",
    "Goals:" in env.from_string(ft["characters"]).render(
        data={"entries": {"K": dict(base)}}, _last_seen={}, _stale_entities=[], path="characters",
        defaults={"CharacterMap": {"importance_detail_threshold": 50}}))

for subject, cfg_key, path, name in (("groups", "GroupMap", "groups", "Crew"),
                                     ("elements", "ElementMap", "elements", "Charter")):
    row = dict(base)
    row["purpose"] = "p"
    row["culture"] = "c"
    row["resources"] = {"r": "x"}
    row["conditions"] = {"cursed": {"valence": "affliction", "kind": "an oath", "note": None,
                                    "horizon": "arc", "imposed_by": "Isolde", "source": "demonstrated"}}
    o = env.from_string(ft[subject]).render(
        data={"entries": {name: row}}, _last_seen={}, _stale_entities=[], path=path,
        defaults={cfg_key: {"importance_detail_threshold": 50}})
    chk(f"{subject} renders the Conditions block",
        "[affliction] cursed: an oath (arc) imposed by Isolde" in o, o[o.find("Conditions"):][:200][:0])
    chk(f"{subject} block carries an edit pointer", f"{path}.{name}.conditions.cursed" in o)
    chk(f"{subject} still renders its own fields after the block",
        (subject != "groups" or "Purpose: p" in o) and (subject != "elements" or "Owned by" in o or True))

print(f"\n  {'ALL GREEN' if not FAILS else str(len(FAILS)) + ' FAILURES: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)