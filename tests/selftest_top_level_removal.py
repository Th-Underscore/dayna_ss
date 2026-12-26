"""Hermetic checks for the ignored top-level entry removal (entries.<slug>)."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
configure_subject_names(sp)
CHAR = sp.definitions["Character"]
ELEMENT = sp.definitions["Element"]
KNOW = sp.definitions["Knowledge"]
EVENTS = sp.definitions["Events"]
ds = DataSummarizer.__new__(DataSummarizer)

FAILS: list[str] = []


class _PM:
    def done_step(self, *a, **k):
        pass

    def update_step(self, *a, **k):
        pass

    def warn_step(self, *a, **k):
        pass


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def knowledge_data():
    return {"entries": {"ossic_cuts_right_hand": {"fact": "x", "type": "fact", "status": "active"}}}


def validate(resp, data, schema):
    return ds._validate_branch_updates("branch", data, json.dumps(resp), schema_class=schema)


# --- the top-level removal is dropped silently ----------------------------------------------
data = knowledge_data()
valid, errors = validate([{"path": "entries.ossic_cuts_right_hand", "value": None}], data, KNOW)
chk("entries.<slug> null-removal is ignored", valid == [] and errors == [], f"valid={valid} errors={errors}")

data = knowledge_data()
valid, errors = validate([{"op": "remove", "path": "/entries/ossic_cuts_right_hand"}], data, KNOW)
chk("RFC 6902 remove on entries/<slug> is ignored", valid == [] and errors == [], f"valid={valid} errors={errors}")

data = {"scenes": {"Trial Ring": {"summary": "x"}}}
valid, errors = validate([{"path": "scenes.Trial Ring", "value": None}], data, EVENTS)
chk("archive bucket entry on the Events root is ignored",
    valid == [] and errors == [], f"valid={valid} errors={errors}")

# --- inner-map removals stay legal ---------------------------------------------------------
cd = {"goals": {"a": {"want": "x"}}, "current_state": {"conditions": {"damp_wick": {"kind": "x"}}}}
valid, errors = validate([{"path": "current_state.conditions.damp_wick", "value": None}], cd, CHAR)
chk("character condition removal still applies",
    errors == [] and len(valid) == 1 and valid[0].get("remove") is True, f"valid={valid} errors={errors}")

valid, errors = validate([{"path": "goals.a", "value": None}], cd, CHAR)
chk("character goal removal still applies", errors == [] and len(valid) == 1 and valid[0].get("remove") is True)

ed = {"held_by": {"Kira Hakari": 50}, "attributes": {}}
valid, errors = validate([{"path": "held_by.Kira Hakari", "value": None}], ed, ELEMENT)
chk("element held_by removal still applies (Element is not a subject root)",
    errors == [] and len(valid) == 1 and valid[0].get("remove") is True, f"valid={valid} errors={errors}")

# --- a valid update beside the ignored removal still goes through ---------------------------
data = knowledge_data()
valid, errors = validate(
    [
        {"path": "entries.ossic_cuts_right_hand", "value": None},
        {"path": "entries.brand_new_fact", "value": {"fact": "y", "type": "fact", "status": "active"}},
    ],
    data, KNOW,
)
chk("sibling valid update survives the ignored removal",
    errors == [] and len(valid) == 1 and valid[0]["path"] == "entries.brand_new_fact",
    f"valid={valid} errors={errors}")

# --- the entry survives apply ---------------------------------------------------------------
data = knowledge_data()
valid, errors = validate([{"path": "entries.ossic_cuts_right_hand", "value": None}], data, KNOW)
ds._apply_validated_updates("knowledge", data, valid, "phase", _PM())
chk("the entry is still in the data after apply", "ossic_cuts_right_hand" in data["entries"], str(data))

# --- a non-entry removal is still a validation error -----------------------------------------
data = knowledge_data()
valid, errors = validate([{"path": "entries.ossic_cuts_right_hand.fact", "value": None}], data, KNOW)
chk("null on a struct field inside an entry is still allowed as a field value",
    valid and valid[0]["value"] is None and not valid[0].get("remove"), f"valid={valid} errors={errors}")

if FAILS:
    print(f"\nFAILED ({len(FAILS)}): {FAILS}")
    sys.exit(1)
print("\nall checks passed")
