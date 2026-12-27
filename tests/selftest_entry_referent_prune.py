"""Hermetic checks for the whole-entry-write referent prune (Layer 4c bypass)."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.parsing import prune_unresolvable_referents  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
configure_subject_names(sp)
ELEMENT = sp.definitions["Element"]
EVENT = sp.definitions["StoryEvent"]
ELEMENTS = sp.definitions["Elements"]

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


SUBJECTS_DATA = {
    "characters": {"entries": {"Kira Hakari": {}, "The Examiner's chalk slate": {}}},
    "groups": {"entries": {"Halcyon Forge Academy": {}}},
    "elements": {"entries": {"Ashen Gate": {}, "ember-stone": {}}},
    "knowledge": {"entries": {"kindling_fist_name_and_cost": {}}},
}

# 1. An element written whole carries `relationships` (target: characters) past Layer 4c:
#    a wrong-subject key is dropped, a punctuation variant is canonicalized, a live key stays.
value = {"relationships": {
    "Kira Hakari": {"relation": "ally"},
    "Ashen Gate": {"relation": "self"},
    "the examiners chalk slate": {"relation": "authority"},
}}
logged: list[str] = []
changed = prune_unresolvable_referents(ELEMENT, value, SUBJECTS_DATA, {}, log_fn=logged.append)
keys = sorted(value["relationships"])
chk("a wrong-subject relationship key is dropped", "Ashen Gate" not in keys, str(keys))
chk("a live key is kept", "Kira Hakari" in keys, str(keys))
chk("a punctuation variant is canonicalized onto the live key",
    "The Examiner's chalk slate" in keys and "the examiners chalk slate" not in keys, str(keys))
chk("both changes are counted", changed == 2, str(changed))
chk("each change is logged", len(logged) == 2 and any("dropped" in m for m in logged), str(logged))

# 2. A story event written whole: `learned` names knowledge entries, `participants` characters.
event = {"learned": {"kindling_fist_named": {"importance": 50},
                     "kindling_fist_name_and_cost": {"importance": 50}},
         "participants": {"Kira Hakari": {}, "the chewing girl": {}},
         "setpieces": {"ember-stone": {}}}
prune_unresolvable_referents(EVENT, event, SUBJECTS_DATA, {}, log_fn=lambda _m: None)
chk("a never-minted knowledge slug is dropped from learned",
    list(event["learned"]) == ["kindling_fist_name_and_cost"], str(list(event["learned"])))
chk("a provisional participant name is dropped", list(event["participants"]) == ["Kira Hakari"],
    str(list(event["participants"])))
chk("a live setpiece key is kept", list(event["setpieces"]) == ["ember-stone"], str(event["setpieces"]))

# 3. An entry minted earlier this turn is a live referent (the turn ledger).
ledger = {"knowledge": {"fresh_fact"}}
event2 = {"learned": {"fresh_fact": {"importance": 50}}}
prune_unresolvable_referents(EVENT, event2, SUBJECTS_DATA, ledger, log_fn=lambda _m: None)
chk("a knowledge entry minted this turn stays referable", list(event2["learned"]) == ["fresh_fact"],
    str(event2["learned"]))

# 4. The same prune runs on a whole-entry branch update (`entries.<name>` = {...}).
class _PM:
    def done_step(self, *a, **k):
        pass

    def update_step(self, *a, **k):
        pass

    def warn_step(self, *a, **k):
        pass


ds = DataSummarizer.__new__(DataSummarizer)
collabs = ds._ensure_collabs()
updates = collabs._updates
updates.turn.all_subjects_data = SUBJECTS_DATA
updates.turn.turn_new_entries = {}
data = {"entries": {}}
resp = [{
    "path": "entries.New Thing",
    "value": {"description": "x", "relationships": {"Kira Hakari": {"relation": "ally"},
                                                    "Ashen Gate": {"relation": "self"}}},
}]
valid, errors = ds._validate_branch_updates("elements", data, json.dumps(resp), schema_class=ELEMENTS)
chk("the whole-entry write itself validates", not errors, str(errors))
ds._apply_validated_updates("elements", data, valid, "phase", _PM(), schema_class=ELEMENTS)
stored = data["entries"].get("New Thing") or {}
chk("the entry is stored", bool(stored), str(data))
chk("its dangling relationship key is dropped on apply",
    list((stored.get("relationships") or {})) == ["Kira Hakari"], str(stored.get("relationships")))

print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all entry-referent-prune checks passed'}")
sys.exit(1 if FAILS else 0)
