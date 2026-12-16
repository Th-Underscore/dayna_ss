"""StoryEvent.setpieces + the cast_map filter rename.

setpieces targets elements and is pre-filled at scene archival from
current_scene.now.who.elements so the reference is captured while the scene's
element cast is known. It uses its own EventSetpiece struct, NOT EventParticipant,
because `present` asks a question with a real answer for people and groups and none at
all for props -- a prop is present whenever it is listed. The `participants` Jinja filter
was renamed `cast_map` because it is generic over the cast slice; the old name is gone by
design.
"""
import json
import sys
import tempfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.formatting import _get_jinja_env  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

failures = []


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond:
        failures.append(label)


env = _get_jinja_env()
SCENEAGG = ROOT / "user_data/example/schemas/subjects_schema_sceneagg.json"
NOSCHEMA = ROOT / "user_data/example/schemas/subjects_schema_noschema.json"
FMT = ROOT / "user_data/example/format_templates.json"

# --- filter rename ---------------------------------------------------------
check("cast_map" in env.filters, "cast_map filter is registered")
check("participants" not in env.filters, "the old 'participants' filter is gone (breaking change)")
who = [{"name": "The Ashen Gate"}, {"name": "Ember-stone"}]
out = env.from_string("{{ who | cast_map | tojson }}").render(who=who)
check(json.loads(out) == {
    "The Ashen Gate": {"importance": {"score": 50, "reason": "", "faction": "positive"}},
    "Ember-stone": {"importance": {"score": 50, "reason": "", "faction": "positive"}},
}, "cast_map builds the {importance} map from any cast slice")

# --- schema, both files ----------------------------------------------------
for path in (SCENEAGG, NOSCHEMA):
    d = json.loads(path.read_text(encoding="utf-8"))
    d = d.get("definitions", d)
    se = d.get("StoryEvent", {})
    tag = path.name[:22]
    check(se.get("fields", {}).get("setpieces") == "dict[str, EventSetpiece]",
          f"{tag}: setpieces is dict[str, EventSetpiece]")
    check(se.get("fields", {}).get("participants") == "dict[str, EventParticipant]",
          f"{tag}: participants stays dict[str, EventParticipant]")
    check("present" in d.get("EventParticipant", {}).get("fields", {})
          and "present" not in d.get("EventSetpiece", {}).get("fields", {}),
          f"{tag}: present is participants-only")
    rf = se.get("defaults", {}).get("relationship_format", {})
    check(rf.get("setpieces", {}).get("target_type") == "element",
          f"{tag}: setpieces target_type is element")
    check(rf.get("setpieces", {}).get("relationship_definition") == "EventSetpiece",
          f"{tag}: setpieces points at EventSetpiece")
    check("participants" in rf and "setpieces" in rf,
          f"{tag}: participants preserved alongside setpieces")
    check(s.count if False else "setpieces_placeholder" in path.read_text(encoding="utf-8"),
          f"{tag}: setpieces_placeholder declared")

# --- archive template ------------------------------------------------------
tmpl = json.loads(SCENEAGG.read_text(encoding="utf-8"))
tmpl = tmpl.get("definitions", tmpl)["Scenes"]["defaults"]["archive_template"]
check("setpieces" in tmpl, "Scenes archive_template carries a setpieces hole")
check("| participants" not in tmpl, "archive template uses cast_map, not the dead filter")

scene = {
    "_scene_number": 4, "what": "The trial is read.",
    "start": {"when": {"date": "D1", "time": "dawn", "specific_time": "x"},
              "why": [{"details": "the slate guttered"}]},
    "now": {"when": {"date": "D1", "time": "noon", "specific_time": "y"},
            "who": {"characters": [{"name": "Kira"}],
                    "elements": [{"name": "Chalk slate"}, {"name": "Ashen Gate"}]}},
}
j = json.loads(env.from_string(tmpl).render(current_scene=scene))
check(set(j["participants"]) == {"Kira"}, "participants still pre-filled from the cast")
check(set(j["setpieces"]) == {"Chalk slate", "Ashen Gate"},
      "setpieces pre-filled from who.elements")
check(j["setpieces"]["Chalk slate"]["importance"]["score"] == 50,
      "pre-filled setpieces carry the default importance")

empty = dict(scene)
empty["now"] = {"when": scene["now"]["when"], "who": {"characters": [{"name": "Kira"}], "elements": []}}
j2 = json.loads(env.from_string(tmpl).render(current_scene=empty))
check(j2["setpieces"] == {}, "an empty element cast yields an empty setpieces map, not a crash")

# --- render block ----------------------------------------------------------
fmt = json.loads(FMT.read_text(encoding="utf-8"))
check("setpieces" in fmt["scene"], "the scene template renders a Setpieces block")

# --- validation ------------------------------------------------------------
tmp = Path(tempfile.mkdtemp()) / "s.json"
tmp.write_text(json.dumps(json.loads(NOSCHEMA.read_text(encoding="utf-8"))), encoding="utf-8")
sp = SchemaParser(str(tmp), include_descriptions=True)
full = {"title": "T", "formal_name": "N/A", "aliases": [],
        "start": {"date": "1", "time": "t", "specific_time": "s", "_message_node": "1"},
        "end": {"date": "1", "time": "t", "specific_time": "s", "_message_node": "2"},
        "summary": "s", "catalyst": "c", "outcome": "o",
        "participants": {"Kira": {"importance": {"score": 80, "reason": "r", "faction": "positive"},
                        "present": True}},
        "importance": {"score": 60, "reason": "r", "faction": "neutral"}, "learned": {}}
with_sp = dict(full, setpieces={"Slate": {"importance": {"score": 70, "reason": "r", "faction": "neutral"}}})
check(not sp.validate_data(with_sp, "StoryEvent"), "a StoryEvent with setpieces validates")
check(not sp.validate_data(dict(full, setpieces={}), "StoryEvent"), "an empty setpieces map validates")
check(any("setpieces" in e for e in sp.validate_data(full, "StoryEvent")),
      "omitting setpieces is rejected (symmetric with participants)")

example = str(sp.generate_example_json(sp.get_subject_classes()["events"]))
check("setpieces" in example, "the LLM-facing example JSON contains setpieces")
shutil.rmtree(tmp.parent)

print(f"\n{'ALL PASSED' if not failures else 'FAILURES: ' + str(len(failures))} ({len(failures)} failures)")
sys.exit(1 if failures else 0)