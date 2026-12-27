"""Hermetic checks for out-of-range list index paths in branch updates."""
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
CURRENT_SCENE = sp.definitions["CurrentScene"]
ds = DataSummarizer.__new__(DataSummarizer)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def scene_data():
    return {
        "what": "a scene",
        "now": {
            "who": {
                "characters": [{"name": "Kira Hakari", "state": {"location": "the gate"}}],
                "groups": [],
                "elements": [{"name": "Ashen Gate", "state": {"location": "behind them"}}],
            },
            "when": {"date": "N/A", "time": "Morning", "specific_time": "08:00"},
            "where": "the gate",
            "why": [],
        },
        "start": {"who": {"characters": [], "groups": [], "elements": []}},
    }


def validate(resp, data):
    return ds._validate_branch_updates("current_scene", data, json.dumps(resp), schema_class=CURRENT_SCENE)


# --- a gap (index > len) is rejected, not padded with None --------------------------------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.3.state.location", "value": "in her fist"}], data)
chk("gap index produces an error", len(errors) == 1 and not valid, f"{valid} {errors}")
chk("error names the index, the prefix and the count",
    "index 3 is out of range" in errors[0] and "'now.who.elements'" in errors[0]
    and "has 1 entrie(s)" in errors[0] and "use 1 to append" in errors[0], errors[0])
chk("no None placeholder was materialised",
    all(isinstance(e, dict) for e in data["now"]["who"]["elements"]),
    str(data["now"]["who"]["elements"]))

# --- a two-step gap (index 4 with len 1) is rejected too ----------------------------------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.4.name", "value": "the Examiner"}], data)
chk("index 4 with 1 entry is rejected", len(errors) == 1 and not valid, str(errors))

# --- a field write below the append index is rejected (it would mint a blank entry) ------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.1.name", "value": "the Examiner"}], data)
chk("field write at the append index is rejected", len(errors) == 1 and not valid, str(errors))
chk("the rejection says the entry does not exist",
    "does not name an existing entry" in errors[0] and "write the whole entry at index 1" in errors[0], errors[0])
chk("no blank entry was materialised",
    len(data["now"]["who"]["elements"]) == 1, str(data["now"]["who"]["elements"]))

data = scene_data()
valid, errors = validate([{"path": "now.who.elements.1.state.location", "value": "in her fist"}], data)
chk("nested field write at the append index is rejected", len(errors) == 1 and not valid, str(errors))
chk("the append-index rejection carries the list length",
    "has 1 entrie(s)" in errors[0] and "valid indices 0-0" in errors[0], errors[0])

# --- sequential field writes at the append index are both rejected ---------
data = scene_data()
valid, errors = validate([
    {"path": "now.who.characters.1.name", "value": "Soren Hakari"},
    {"path": "now.who.characters.2.name", "value": "the Examiner"},
], data)
chk("two field writes past the cast are rejected", len(errors) == 2 and not valid, f"{valid} {errors}")
chk("characters list unchanged",
    len(data["now"]["who"]["characters"]) == 1
    and isinstance(data["now"]["who"]["characters"][0], dict),
    str(data["now"]["who"]["characters"]))

# --- a whole-entry append at index == len stays valid -------------------------------------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.1", "value": {"name": "the Examiner", "state": {"location": "at the arch"}}}], data)
chk("whole-entry append is accepted", valid and not errors, str(errors))

# --- negative indices are rejected (recursive_get/recursive_set do not index from the end) ---
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.-1.state.location", "value": "in her fist"}], data)
chk("negative index is rejected", len(errors) == 1 and "negative index -1 is not supported" in errors[0], str(errors))
chk("the list was left untouched", len(data["now"]["who"]["elements"]) == 1, str(data["now"]["who"]["elements"]))

# --- a terminal write past the end is clamped to an append (RFC 6902 - semantics) --------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.3", "value": {"name": "the wick flake", "state": {"location": "in the dish"}}}], data)
chk("terminal gap index is clamped to an append", valid and not errors, f"{valid} {errors}")
chk("the clamped update targets the append index", valid and valid[0]["keyList"][-1] == "1", str(valid))
chk("no None placeholders from a terminal gap",
    data["now"]["who"]["elements"] == [{"name": "Ashen Gate", "state": {"location": "behind them"}}],
    str(data["now"]["who"]["elements"]))

data = scene_data()
valid, errors = validate([{"op": "remove", "path": "/now/who/elements/3"}], data)
chk("removing past the end is still rejected",
    len(errors) == 1 and "index 3 is out of range" in errors[0], str(errors))

data = scene_data()
valid, errors = validate([{"op": "remove", "path": "now.who.elements.3"}], data)
chk("a dotted path in a remove op still resolves to the list index",
    len(errors) == 1 and "index 3 is out of range" in errors[0], str(errors))

data = scene_data()
valid, errors = validate([{"path": "now.who.elements.1", "value": {"name": "the wick flake"}}], data)
chk("terminal append index is accepted", valid and not errors, str(errors))
from extensions.dayna_ss.utils.path_utils import recursive_set  # noqa: E402
for _u in valid:
    recursive_set(data, _u["keyList"], _u["value"])
chk("the terminal append lands as a dict",
    len(data["now"]["who"]["elements"]) == 2
    and isinstance(data["now"]["who"]["elements"][1], dict), str(data["now"]["who"]["elements"]))

data = scene_data()
data["now"]["who"]["elements"][0]["state"]["carrying"] = ["a, b"]
valid, errors = validate([{"path": "now.who.elements.0.state.carrying.3", "value": "a wick"}], data)
chk("terminal gap index on a scalar list clamps to an append",
    valid and not errors and valid[0]["keyList"][-1] == "1", f"{valid} {errors}")

# --- sequential patch semantics: each op sees what the earlier ops did --------------------
data = scene_data()
data["now"]["who"]["groups"] = []
valid, errors = validate([
    {"path": "now.who.groups.0", "value": {"name": "The applicants", "state": {"location": "at the arch"}}},
    {"path": "now.who.groups.1", "value": {"name": "The forge hands", "state": {"location": "at the gate"}}},
], data)
chk("two appends by index in one batch are both accepted",
    len(valid) == 2 and not errors, f"{valid} {errors}")

valid, errors = validate([
    {"path": "now.who.elements.1", "value": {"name": "the Examiner", "state": {"location": "at the arch"}}},
    {"path": "now.who.elements.1.state.mood", "value": "brisk"},
], data)
chk("a field write to an entry appended earlier in the batch is accepted",
    len(valid) == 2 and not errors, f"{valid} {errors}")

valid, errors = validate([
    {"path": "now.who.elements.1", "value": {"name": "the Examiner", "state": {"location": "at the arch"}}},
    {"path": "now.who.elements.2.state.mood", "value": "brisk"},
], data)
chk("a field write one past the grown list is still rejected",
    len(valid) == 1 and len(errors) == 1 and "does not name an existing entry" in errors[0], f"{valid} {errors}")

data["now"]["who"]["elements"][0]["state"]["carrying"] = []
valid, errors = validate([
    {"path": "now.who.elements.0.state.carrying.0", "value": "a wick"},
    {"path": "now.who.elements.0.state.carrying.1", "value": "a flint"},
], data)
chk("consecutive scalar appends in one batch are accepted",
    len(valid) == 2 and not errors, f"{valid} {errors}")
valid, errors = validate([
    {"path": "now.who.elements.1", "value": {"name": "the Examiner", "state": {"location": "at the arch"}}},
    {"path": "now.who.elements.1", "value": {"name": "the Examiner", "state": {"location": "at the gate"}}},
], data)
chk("a later op in the batch may overwrite the entry it just appended",
    len(valid) == 2 and not errors, f"{valid} {errors}")

# --- replacing the whole list still works -------------------------------------------------
data = scene_data()
valid, errors = validate([
    {"path": "now.who.elements", "value": [
        {"name": "Ashen Gate", "state": {"location": "behind them"}},
        {"name": "the Examiner", "state": {"location": "at the arch"}},
    ]},
], data)
chk("whole-list replace is unaffected", valid and not errors, str(errors))

# --- an empty list cannot be written through at index 0 ---------------------------
data = scene_data()
data["now"]["who"]["groups"] = []
valid, errors = validate([{"path": "now.who.groups.0.name", "value": "The applicants"}], data)
chk("index 0 field write on an empty list is rejected", len(errors) == 1 and not valid, str(errors))
chk("the empty list stays empty", data["now"]["who"]["groups"] == [], str(data["now"]["who"]["groups"]))

valid, errors = validate([{"path": "now.who.groups.0", "value": {"name": "The applicants"}}], data)
chk("whole-entry append at 0 on an empty list is accepted", valid and not errors, str(errors))

data = scene_data()
data["now"]["who"]["groups"] = []
valid, errors = validate([{"path": "now.who.groups.1.name", "value": "The applicants"}], data)
chk("index 1 on an empty list is rejected", len(errors) == 1 and "valid indices none" in errors[0], str(errors))

if FAILS:
    print(f"\n{len(FAILS)} FAILURES: {FAILS}")
    sys.exit(1)
print("\nall cast index path checks passed")
