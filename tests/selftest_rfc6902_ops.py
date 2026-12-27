"""Hermetic checks for the '-' append token and the RFC 6902 move/copy ops."""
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
        "quirks": ["hums", "taps the table"],
        "status": "at the ring",
        "_last_state": {"location": "the gate"},
    }


def validate(resp, data):
    return ds._validate_branch_updates("characters", data, json.dumps(resp), schema_class=CHAR)


def apply_ops(resp):
    data = entry_data()
    valid, errors = validate(resp, data)
    ds._apply_validated_updates("characters", data, valid, "phase", _PM())
    return data, valid, errors


# --- parsing -------------------------------------------------------------------------------
parsed = ds._parse_llm_field_updates(json.dumps([
    {"op": "move", "from": "/goals/drill_kindling_fist", "path": "/goals/renamed"},
    {"op": "copy", "from": "/status", "path": "/quirks/-"},
]), "characters")
chk("move and copy parse", len(parsed) == 2, str(parsed))
chk("move keeps its op, target and source keys",
    parsed[0]["op"] == "move" and parsed[0]["keys"] == ["goals", "renamed"]
    and parsed[0]["from_keys"] == ["goals", "drill_kindling_fist"], str(parsed[0]))
chk("copy decodes the '-' append token in its target pointer",
    parsed[1]["op"] == "copy" and parsed[1]["keys"] == ["quirks", "-"]
    and parsed[1]["from_keys"] == ["status"], str(parsed[1]))

nofrom = ds._parse_llm_field_updates(json.dumps([{"op": "move", "path": "/a/b"}]), "characters")
chk("a move without 'from' is rejected", nofrom == [], str(nofrom))

# --- '-' append token (native dotted form and JSON Pointer) ---------------------------------
data, valid, errors = apply_ops([{"path": "quirks.-", "value": "snaps fingers"}])
chk("dotted '.-' appends to the list",
    not errors and data["quirks"] == ["hums", "taps the table", "snaps fingers"], f"{data['quirks']} {errors}")

data, valid, errors = apply_ops([{"op": "add", "path": "/quirks/-", "value": "snaps fingers"}])
chk("pointer '/-' appends to the list",
    not errors and data["quirks"] == ["hums", "taps the table", "snaps fingers"], f"{data['quirks']} {errors}")

data, valid, errors = apply_ops([{"path": "quirks.-.x", "value": 1}])
chk("'-' in an intermediate position is rejected",
    not valid and any("'-' appends to a list and must be the final key" in e for e in errors), str(errors))

data, valid, errors = apply_ops([{"op": "remove", "path": "/quirks/-"}])
chk("removing '-' is rejected",
    not valid and any("'-' appends and cannot be removed" in e for e in errors), str(errors))

# --- '-' on a non-list container ------------------------------------------------------------
ELEM = sp.definitions["Element"]
STORY_EVENT = sp.definitions["StoryEvent"]


def validate_cls(cls, resp, data):
    return ds._validate_branch_updates("x", data, json.dumps(resp), schema_class=cls)


_valid, errors = validate_cls(ELEM, [{"path": "events.-", "value": "a fact"}],
                              {"events": {}, "traits": {}, "aliases": []})
chk("'-' on a map field is rejected with the map shape and the REFERENT KEYS pointer",
    not _valid and any("'events' is a map keyed by name" in e and "REFERENT KEYS" in e for e in errors), str(errors))

_valid, errors = validate_cls(ELEM, [{"path": "traits.-", "value": "x"}],
                              {"events": {}, "traits": {}, "aliases": []})
chk("'-' on a plain map field names the keyed-by-name form without a referent pointer",
    not _valid and any("'traits' is a map keyed by name" in e and "REFERENT KEYS" not in e for e in errors), str(errors))

_valid, errors = validate_cls(ELEM, [{"path": "importance.-", "value": 1}],
                              {"importance": {"score": 50}})
chk("'-' on an object field is rejected as an object of named fields",
    not _valid and any("'importance' is an object of named fields" in e for e in errors), str(errors))

_valid, errors = validate_cls(ELEM, [{"path": "aliases.-", "value": "an alias"}],
                              {"events": {}, "traits": {}, "aliases": []})
chk("'-' on a real list field still appends",
    len(_valid) == 1 and not errors, str(errors))

_valid, errors = validate_cls(CHAR, [{"path": "relationships.-", "value": {"relation": "x"}}],
                              {"relationships": {"Soren Hakari": []}})
chk("'-' on a map-of-lists field is rejected at the map level",
    not _valid and any("'relationships' is a map keyed by name" in e for e in errors), str(errors))

_valid, errors = validate_cls(CHAR, [{"path": "relationships.Soren Hakari.-", "value": {"relation": "x"}}],
                              {"relationships": {"Soren Hakari": []}})
chk("'-' inside a map-of-lists field appends to the list",
    len(_valid) == 1 and not errors, str(errors))

_valid, errors = validate_cls(STORY_EVENT, [{"path": "learned.-", "value": "a_slug"}], {"learned": {}})
chk("'-' on the event learned map is rejected",
    not _valid and any("'learned' is a map keyed by name" in e for e in errors), str(errors))

# --- add on an array index inserts (RFC 6902 4.1) ------------------------------------------
data, valid, errors = apply_ops([{"op": "add", "path": "/quirks/0", "value": "clears throat"}])
chk("add at an existing array index inserts and shifts",
    not errors and data["quirks"] == ["clears throat", "hums", "taps the table"], f"{data['quirks']} {errors}")

data, valid, errors = apply_ops([{"op": "add", "path": "/quirks/2", "value": "snaps fingers"}])
chk("add at index == len appends",
    not errors and data["quirks"] == ["hums", "taps the table", "snaps fingers"], f"{data['quirks']} {errors}")

data, valid, errors = apply_ops([{"op": "replace", "path": "/quirks/0", "value": "clears throat"}])
chk("replace at an array index overwrites instead of inserting",
    not errors and data["quirks"] == ["clears throat", "taps the table"], f"{data['quirks']} {errors}")

data, valid, errors = apply_ops([{"path": "quirks.0", "value": "clears throat"}])
chk("the native path/value form still overwrites a list index",
    not errors and data["quirks"] == ["clears throat", "taps the table"], f"{data['quirks']} {errors}")

# --- move / copy ---------------------------------------------------------------------------
data, valid, errors = apply_ops([{"op": "move", "from": "/goals/drill_kindling_fist", "path": "/goals/renamed"}])
chk("move deletes the source and writes the value at the target",
    not errors and "drill_kindling_fist" not in data["goals"]
    and data["goals"].get("renamed") == {"want": "x"}
    and "swear_annex_oath" in data["goals"], f"{data['goals']} {errors}")

data, valid, errors = apply_ops([{"op": "copy", "from": "/goals/drill_kindling_fist", "path": "/goals/copy_of"}])
chk("copy keeps the source and writes a duplicate at the target",
    not errors and data["goals"].get("copy_of") == {"want": "x"}
    and data["goals"].get("drill_kindling_fist") == {"want": "x"}, f"{data['goals']} {errors}")
chk("the copied value is a separate object",
    data["goals"].get("copy_of") is not data["goals"].get("drill_kindling_fist"))

data, valid, errors = apply_ops([{"op": "move", "from": "/goals/never_existed", "path": "/goals/b"}])
chk("move from a missing source is rejected",
    not valid and any("move source 'goals.never_existed' does not exist" in e for e in errors), str(errors))

data, valid, errors = apply_ops([{"op": "copy", "from": "/goals/never_existed", "path": "/goals/b"}])
chk("copy from a missing source is rejected",
    not valid and any("copy source 'goals.never_existed' does not exist" in e for e in errors), str(errors))

data, valid, errors = apply_ops([{"op": "move", "from": "/goals/drill_kindling_fist", "path": "/goals/drill_kindling_fist/x"}])
chk("a move into itself is rejected",
    not valid and any("cannot move 'goals.drill_kindling_fist' into itself" in e for e in errors), str(errors))

data, valid, errors = apply_ops([{"op": "copy", "from": "/_last_state/location", "path": "/status"}])
chk("copy from a private path is rejected",
    not valid and any("cannot copy a private field" in e for e in errors), str(errors))

data, valid, errors = apply_ops([{"op": "move", "from": "/status", "path": "/goals/x"}])
chk("moving a struct field is rejected (removal policy)",
    not valid and any("only an entry inside a container can be moved" in e for e in errors), str(errors))

# `-` appends into a list, so a missing container it creates must be a list, not a dict
# keyed by '-' (s165: relationships.<name>.- stored {"-": {...}} where the schema declares
# a list — CharacterRelationships is an alias for list[CharacterRelationship]).
from extensions.dayna_ss.utils.path_utils import recursive_set  # noqa: E402

fresh: dict = {}
recursive_set(fresh, ["relationships", "the girl in front", "-"], {"relation": "x"})
chk("an append into a missing relationship slot creates a list",
    fresh == {"relationships": {"the girl in front": [{"relation": "x"}]}}, str(fresh))

fresh2: dict = {}
recursive_set(fresh2, ["aliases", "-"], "a")
chk("an append into a missing list field creates a list", fresh2 == {"aliases": ["a"]}, str(fresh2))

data, valid, errors = apply_ops([{"path": "relationships.the girl in front.-",
                                  "value": {"relation": "fellow applicant"}}])
chk("a branch-update append into a missing relationship slot stores a list",
    isinstance(data.get("relationships", {}).get("the girl in front"), list),
    str(data.get("relationships")))

print(f"\n{len(FAILS)} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
