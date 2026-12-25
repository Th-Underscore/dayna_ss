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

# --- index == len is a legitimate append and yields a struct, never None ------------------
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.1.name", "value": "the Examiner"}], data)
chk("append index is accepted", valid and not errors, str(errors))
chk("the appended item is a dict, not None",
    len(data["now"]["who"]["elements"]) == 2
    and isinstance(data["now"]["who"]["elements"][1], dict),
    str(data["now"]["who"]["elements"]))

# --- sequential appends in one response are accepted in order -----------------------------
data = scene_data()
valid, errors = validate([
    {"path": "now.who.characters.1.name", "value": "Soren Hakari"},
    {"path": "now.who.characters.2.name", "value": "the Examiner"},
], data)
chk("two sequential appends validate", len(valid) == 2 and not errors, f"{valid} {errors}")
chk("characters list grew to 3 dicts",
    len(data["now"]["who"]["characters"]) == 3
    and all(isinstance(c, dict) for c in data["now"]["who"]["characters"]),
    str(data["now"]["who"]["characters"]))

# --- negative indices are rejected (recursive_get/recursive_set do not index from the end) ---
data = scene_data()
valid, errors = validate([{"path": "now.who.elements.-1.state.location", "value": "in her fist"}], data)
chk("negative index is rejected", len(errors) == 1 and "negative index -1 is not supported" in errors[0], str(errors))
chk("the list was left untouched", len(data["now"]["who"]["elements"]) == 1, str(data["now"]["who"]["elements"]))

# --- replacing the whole list still works -------------------------------------------------
data = scene_data()
valid, errors = validate([
    {"path": "now.who.elements", "value": [
        {"name": "Ashen Gate", "state": {"location": "behind them"}},
        {"name": "the Examiner", "state": {"location": "at the arch"}},
    ]},
], data)
chk("whole-list replace is unaffected", valid and not errors, str(errors))

# --- an empty list accepts index 0 (append) and rejects 1 ---------------------------------
data = scene_data()
data["now"]["who"]["groups"] = []
valid, errors = validate([{"path": "now.who.groups.0.name", "value": "The applicants"}], data)
chk("index 0 on an empty list appends", valid and not errors, str(errors))
chk("the appended group is a dict", data["now"]["who"]["groups"] == [{}], str(data["now"]["who"]["groups"]))

data = scene_data()
data["now"]["who"]["groups"] = []
valid, errors = validate([{"path": "now.who.groups.1.name", "value": "The applicants"}], data)
chk("index 1 on an empty list is rejected", len(errors) == 1 and "valid indices none" in errors[0], str(errors))

if FAILS:
    print(f"\n{len(FAILS)} FAILURES: {FAILS}")
    sys.exit(1)
print("\nall cast index path checks passed")
