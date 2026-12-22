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
    for subject, state_cls in (("Character", "CharacterCurrentState"), ("Group", "GroupCurrentState"),
                               ("Element", "ElementCurrentState")):
        chk(f"{tag}: {subject}.current_state is {state_cls}",
            d[subject]["fields"].get("current_state") == state_cls,
            str(d[subject]["fields"].get("current_state")))
        chk(f"{tag}: {state_cls}.conditions is dict[str, Condition]",
            d[state_cls]["fields"].get("conditions") == "dict[str, Condition]",
            str(d[state_cls]["fields"].get("conditions")))
        chk(f"{tag}: {subject} has no top-level conditions",
            "conditions" not in d[subject]["fields"], str(list(d[subject]["fields"])))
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

# --- render: entity_current_state is the one place conditions reach the prompt --------------
ft = json.loads((REPO / "user_data/example/format_templates.json").read_text(encoding="utf-8"))
env = _get_jinja_env()
cond = {
    "blind-when-lying": {"valence": "affliction", "kind": "a curse that blinds him when he lies",
                         "note": "breaks if he speaks truth", "horizon": "arc",
                         "imposed_by": "The Examiner", "source": "stated"},
    "emberroot-gift": {"valence": "boon", "kind": "roots drink deep", "note": None,
                       "horizon": "open", "imposed_by": None, "source": "inferred"},
}


def render(subject, entry):
    return env.from_string(ft["entity_current_state"]).render(
        data={"entries": {"K": entry}}, path=subject, _last_seen={}, _stale_entities=[])


out = render("characters", {"current_state": {"hp": "45/50", "stamina": "3/10", "conditions": cond}})
chk("status block renders", "### Current Status" in out, out[:120])
chk("hp and stamina render", "HP 45/50" in out and "Stamina 3/10" in out, out[:160])
chk("every condition key renders", "blind-when-lying" in out and "emberroot-gift" in out, out[:200])
chk("no unsubstituted jinja leaked", "{%" not in out and "{{" not in out)

chk("conditions alone still open the block",
    "blind-when-lying" in render("characters", {"current_state": {"hp": "", "stamina": "", "conditions": cond}}))
chk("empty conditions render nothing",
    "Current Status" not in render("characters", {"current_state": {"hp": "", "stamina": "", "conditions": {}}}))
chk("a character with no current_state renders nothing",
    "Current Status" not in render("characters", {}))
chk("durability renders on an element",
    "Durability 3/10" in render("elements", {"current_state": {"durability": "3/10", "conditions": {}}}),
    render("elements", {"current_state": {"durability": "3/10", "conditions": {}}})[:160])
chk("a group's conditions render",
    "cursed" in render("groups", {"current_state": {"conditions": {"cursed": cond["blind-when-lying"]}}}))
chk("one entity without a bundle does not hide another's",
    "Kira" in env.from_string(ft["entity_current_state"]).render(
        data={"entries": {"Kira": {"current_state": {"hp": "45/50", "conditions": cond}},
                           "Voss": {"current_state": {}}}}, path="characters", _last_seen={}, _stale_entities=[]),
    )

# The detail blocks (characters/groups/elements) must not render conditions: they sit in the
# scene-stable prefix, while conditions are per-turn live state rendered by entity_current_state.
for subject in ("characters", "groups", "elements"):
    chk(f"{subject} detail template no longer renders conditions",
        "conditions" not in ft[subject], subject)

print(f"\n  {'ALL GREEN' if not FAILS else str(len(FAILS)) + ' FAILURES: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
