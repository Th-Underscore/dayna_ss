"""Hermetic checks for branch-update entry removal and RFC 6902 parsing."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
CHAR = sp.definitions["Character"]
ds = DataSummarizer.__new__(DataSummarizer)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


class _PM:
    def done_step(self, *a, **k):
        pass

    def update_step(self, *a, **k):
        pass

    def warn_step(self, *a, **k):
        pass


def entry_data():
    return {
        "goals": {"drill_kindling_fist": {"want": "x"}, "swear_annex_oath": {"want": "y"}},
        "current_state": {
            "conditions": {"damp_wick": {"kind": "x"}, "brand": {"kind": "y"}},
            "hp": "50/50",
        },
        "quirks": ["hums", "taps the table"],
        "knows": {"damp_wick": "knows"},
        "status": "at the ring",
    }


def validate(resp, data=None):
    return ds._validate_branch_updates("characters", data if data is not None else entry_data(),
                                       json.dumps(resp), schema_class=CHAR)


# --- RFC 6902 parsing ---------------------------------------------------------------------
parsed = ds._parse_llm_field_updates(json.dumps([
    {"op": "remove", "path": "/current_state/conditions/damp_wick"},
    {"op": "replace", "path": "/current_state/hp", "value": "40/50"},
    {"op": "add", "path": "/goals/pass_the_ashen_gate", "value": {"want": "z"}},
]), "characters")
chk("three RFC 6902 ops parse", len(parsed) == 3, str(parsed))
chk("remove keeps its op and dotted path",
    parsed[0]["op"] == "remove" and parsed[0]["path"] == "current_state.conditions.damp_wick"
    and parsed[0]["keys"] == ["current_state", "conditions", "damp_wick"], str(parsed[0]))
chk("replace keeps its value", parsed[1]["value"] == "40/50" and parsed[1]["path"] == "current_state.hp")
chk("add keeps its value", parsed[2]["value"] == {"want": "z"})

esc = ds._parse_llm_field_updates(json.dumps([
    {"op": "remove", "path": "/held_by/the~1annex caretaker"},
    {"op": "remove", "path": "/a~0b/x.y"},
]), "characters")
chk("pointer escaping ~1 -> / and ~0 -> ~",
    esc[0]["keys"] == ["held_by", "the/annex caretaker"], str(esc[0]))
chk("a key containing a dot survives in keys", esc[1]["keys"] == ["a~b", "x.y"], str(esc[1]))

native = ds._parse_llm_field_updates(json.dumps([{"path": "status", "value": "x"}]), "characters")
chk("the native path/value form still parses", len(native) == 1 and native[0]["value"] == "x")
full = ds._parse_llm_field_updates(json.dumps({"entries": {"a": {"status": "x"}}}), "characters")
chk("a full-container response is still not an update list", full == [], str(full))
bad = ds._parse_llm_field_updates(json.dumps([{"op": "test", "path": "/a/b", "value": 1}]), "characters")
chk("an unsupported op is rejected", bad == [], str(bad))


# --- validation ---------------------------------------------------------------------------
valid, errors = validate([{"op": "remove", "path": "/goals/drill_kindling_fist"}])
chk("a remove op on an entry is a valid removal",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate([{"path": "current_state.conditions.damp_wick", "value": None}])
chk("a null on an entry becomes a removal",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate([{"op": "remove", "path": "/status"}])
chk("a remove op on a struct field is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"op": "remove", "path": "/goals/drill_kindling_fist/want"}])
chk("a remove op on a field inside an entry is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"op": "remove", "path": "/goals"}])
chk("a remove op on the container itself is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"op": "remove", "path": "/_last_state/location"}])
chk("a remove op on a private path is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"path": "status", "value": None}])
chk("a null on a plain field stays a normal null value",
    len(valid) == 1 and not valid[0].get("remove") and valid[0]["value"] is None, f"{valid} {errors}")


# --- relationship containers are written one referent at a time ----------------------------
# Re-emitting the whole map forces the model to reproduce every key from memory; that is
# where the fabricated referents and the empty wipes (`knows == {}`) came from.
valid, errors = validate([{"path": "knows", "value": {}}])
chk("an empty whole-map write on knows is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"path": "knows", "value": {"a": "knows", "b": "believes"}}])
chk("a full whole-map write on knows is rejected", not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"op": "replace", "path": "/knows", "value": {}}])
chk("an RFC 6902 replace of the knows map is rejected too",
    not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"path": "knows.halvard_stud_name", "value": "knows"}])
chk("a single knows referent is still accepted",
    len(valid) == 1 and not errors and valid[0]["path"] == "knows.halvard_stud_name", f"{valid} {errors}")

valid, errors = validate([{"path": "knows.damp_wick", "value": None}])
chk("a single knows referent can still be removed",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate([{"path": "goals", "value": {}}])
chk("a non-relationship container is not restricted", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate([{"path": "knows", "value": {}}], data={"knows": {}, "status": "x"})
chk("the guard does not depend on the map being non-empty",
    not valid and bool(errors), f"{valid} {errors}")

many = [{"op": "remove", "path": f"/goals/g{i}"} for i in range(21)]
valid, errors = validate(many)
chk("removals over the per-turn cap are rejected",
    len(valid) == 20 and any("too many removals" in e for e in errors), f"{len(valid)} {errors}")

# --- a container declared through an alias behaves like any other container ---------------
KNOW = sp.definitions["Knowledge"]

def validate_knowledge(resp):
    data = {"entries": {"seal_reacts": {"fact": "The seal reacts.", "type": "fact", "status": "active"}}}
    return ds._validate_branch_updates("knowledge", data, json.dumps(resp), schema_class=KNOW)

valid, errors = validate_knowledge([{"path": "entries.seal_reacts", "value": None}])
chk("a null on an alias-declared map entry becomes a removal",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate_knowledge([{"op": "remove", "path": "/entries/seal_reacts"}])
chk("a remove op on an alias-declared map entry is a valid removal",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate_knowledge([{"path": "entries.seal_reacts", "value": "active"}])
chk("a scalar written to a struct entry is rejected",
    not valid and any("expected an object" in e for e in errors), f"{valid} {errors}")

valid, errors = validate_knowledge([{"path": "entries.seal_reacts.status", "value": "confirmed"}])
chk("a field inside an alias-declared map entry updates normally",
    len(valid) == 1 and not valid[0].get("remove") and valid[0]["value"] == "confirmed", f"{valid} {errors}")

valid, errors = validate_knowledge([{"op": "remove", "path": "/entries/seal_reacts/status"}])
chk("a remove op on a field inside an alias-declared map entry is rejected",
    not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"path": "current_state.conditions", "value": None}])
chk("a null on a container nested in a struct is rejected, not popped",
    not valid and bool(errors), f"{valid} {errors}")

valid, errors = validate([{"path": "current_state.conditions.damp_wick", "value": "damp"}])
chk("a scalar written to a nested struct entry is rejected",
    not valid and any("expected an object" in e for e in errors), f"{valid} {errors}")

# --- application --------------------------------------------------------------------------
def apply_ops(resp, data=None):
    data = data if data is not None else entry_data()
    valid, errors = validate(resp, data)
    ds._apply_validated_updates("characters", data, valid, "phase", _PM())
    return data, valid, errors


data, _, _ = apply_ops([{"op": "remove", "path": "/goals/drill_kindling_fist"}])
chk("dict entry removed, siblings kept",
    "drill_kindling_fist" not in data["goals"] and "swear_annex_oath" in data["goals"], str(data["goals"]))

data, _, _ = apply_ops([{"path": "current_state.conditions.damp_wick", "value": None}])
chk("null-delete removes the condition key",
    "damp_wick" not in data["current_state"]["conditions"]
    and "brand" in data["current_state"]["conditions"], str(data["current_state"]))

data, _, _ = apply_ops([{"op": "remove", "path": "/quirks/0"}])
chk("list index removal drops the element",
    data["quirks"] == ["taps the table"], str(data["quirks"]))

data, _, _ = apply_ops([{"op": "remove", "path": "/goals/never_existed"}])
chk("a removal of an absent key is a no-op",
    "never_existed" not in data["goals"] and "drill_kindling_fist" in data["goals"], str(data["goals"]))

data, valid, _ = apply_ops([{"op": "replace", "path": "/status", "value": "at the gate"}])
chk("a non-remove update still applies normally", data["status"] == "at the gate", str(data))

print(f"\n{len(FAILS)} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
