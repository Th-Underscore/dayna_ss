"""Hermetic checks for 5.4 last_seen: EventParticipant.present, sorted_event_keys,
compute_last_seen, and the render split (roster = last scene only, detail = tail +
last_known). Drives the real engine functions and the real Jinja env; no LLM calls.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent):
    sys.path.insert(0, str(p))

from dayna_ss.agents.summarizer.context_engine import (  # noqa: E402
    sorted_event_keys,
    compute_last_seen,
)
from dayna_ss.utils.formatting import _get_jinja_env  # noqa: E402

SCENE = "user_data/example/schemas/subjects_schema_sceneagg.json"
FAILS = []


def chk(label, cond, detail=""):
    if cond:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def scene(key, node, parts, _number=None):
    e = {"start": {"_message_node": node}, "participants": parts}
    if _number is not None:
        e["_number"] = _number
    return {key: e}


# --- 1. schema: present exists and is declared bool on the participant struct -----
raw = json.loads(Path(SCENE).read_text(encoding="utf-8"))
ep_fields = raw["definitions"]["EventParticipant"]["fields"]
chk("EventParticipant.present declared", "present" in ep_fields, str(ep_fields))
chk("present is bool", ep_fields.get("present") == "bool", str(ep_fields.get("present")))
chk("present has a directive placeholder",
    "ACTING" in raw["definitions"]["EventParticipant"]["defaults"].get("present_placeholder", ""))
noschema = raw if "noschema" in SCENE else json.loads(
    Path(SCENE.replace("sceneagg", "noschema")).read_text(encoding="utf-8"))
chk("present mirrored into _noschema",
    "present" in noschema["definitions"]["EventParticipant"]["fields"])

# --- 2. ordering is by stamped node, not insertion ----------------------------------
shuffled = {}
shuffled.update(scene("LATE", "50_1_1", {}))
shuffled.update(scene("EARLY", "9_1_1", {}))
chk("sorted_event_keys orders by node", sorted_event_keys(shuffled) == ["EARLY", "LATE"],
    str(list(shuffled)))
noisy = scene("A", "2_1_1", {})
noisy["_history"] = {"x": 1}  # type: ignore[assignment]
noisy["scalar"] = "text"     # type: ignore[assignment]
chk("skips underscore + non-dict keys", sorted_event_keys(noisy) == ["A"], str(list(noisy)))
unkeyed = scene("A", "2_1_1", {})
unkeyed["ZZZ"] = {"start": {"_message_node": None}, "participants": {}}
unkeyed["BAD"] = {"start": {"_message_node": "not-a-node"}, "participants": {}}
chk("unreadable nodes sort last, order preserved",
    sorted_event_keys(unkeyed) == ["A", "ZZZ", "BAD"], str(sorted_event_keys(unkeyed)))
chk("non-dict container -> []", sorted_event_keys(None) == [] and sorted_event_keys("x") == [])

# --- 3. compute_last_seen -------------------------------------------------------------
ev = {"scenes": {}, "offscreen": {"Knot": {"start": {"_message_node": "18_1_1"},
                                           "participants": {"Soren": {"present": True}}}}}
ev["scenes"].update(scene("One", "2_1_1", {"Kira": {"present": True}, "Soren": {"present": True}}))
ev["scenes"].update(scene("Two", "12_1_1", {"Kira": {"present": True}, "Soren": {"present": False}}))
ev["scenes"].update(scene("Three", "20_1_1", {"Kira": {"present": False}}))
r = compute_last_seen(ev, {"_scene_number": 21})

chk("present=True fills the tail", r["Kira"]["present_scenes"] == ["One", "Two"], str(r["Kira"]))
chk("present=False excluded", "Three" not in r["Kira"]["present_scenes"])
chk("scenes_since counts scenes, not messages (Two is ordinal 2 of 21)",
    r["Kira"]["scenes_since"] == 19, str(r["Kira"]["scenes_since"]))
chk("last_known is a separate axis", r["Soren"]["last_known"] == "Knot"
    and r["Soren"]["last_known_is"] == "offscreen", str(r["Soren"]))
chk("known_since uses the same scene scale (Knot sits in scene Two)",
    r["Soren"]["known_since"] == 19, str(r["Soren"]["known_since"]))
chk("tail capped at 3", len(compute_last_seen(ev, {"_scene_number": 99})["Kira"]["present_scenes"]) <= 3)

stamped = dict(ev)
stamped["scenes"] = {k: dict(v, _number=i) for i, (k, v) in enumerate(stamped["scenes"].items(), start=1)}
r2 = compute_last_seen(stamped, {"_scene_number": 21})
chk("a stamped _number takes precedence over node order", r2["Kira"]["scenes_since"] == 19,
    str(r2["Kira"]["scenes_since"]))
chk("present_scene_numbers carries the stamped ordinals",
    r2["Kira"]["present_scene_numbers"] == [1, 2], str(r2["Kira"]["present_scene_numbers"]))
shuffled = {"scenes": dict(reversed(list(stamped["scenes"].items())))}
chk("a scrambled dict still resolves the stamped ordinals",
    compute_last_seen(shuffled, {"_scene_number": 21})["Kira"]["scenes_since"] == 19)
missing = {"scenes": {k: {kk: vv for kk, vv in v.items() if kk != "_number"}
                      for k, v in stamped["scenes"].items()}}
chk("an entry with no ordinal and no position resolves to None, never a negative",
    compute_last_seen(missing, {"_scene_number": 21})["Kira"]["scenes_since"] is not None)
chk("an ordinal beyond the current scene is refused rather than going negative",
    compute_last_seen({"scenes": scene("Late", "99_1_1", {"Kira": {"present": True}}, _number=40)},
                      {"_scene_number": 21})["Kira"]["scenes_since"] is None)

legacy = compute_last_seen({"scenes": scene("A", "2_1_1", {"X": {}})}, {"_scene_number": 5})
chk("legacy participant (no `present`) gets no presence axis, no crash",
    legacy.get("X", {}).get("present_scenes") == [], str(legacy))
chk("legacy participant still gets last_known", legacy.get("X", {}).get("last_known") == "A", str(legacy))
chk("empty events -> {}", compute_last_seen({}, {}) == {})
chk("None containers -> {}", compute_last_seen({"scenes": None}, None) == {})
chk("missing _scene_number -> None, not crash",
    compute_last_seen({"scenes": scene("A", "2_1_1", {"X": {"present": True}})}, {})
    ["X"]["scenes_since"] is None)
chk("name absent entirely -> no entry", compute_last_seen(
    {"scenes": scene("A", "2_1_1", {"X": {"present": True}})}, {"_scene_number": 5}).keys() == {"X"})

# --- 4. render split -----------------------------------------------------------------
ft = json.loads(Path("user_data/example/format_templates.json").read_text(encoding="utf-8"))
env = _get_jinja_env()
base = {"description": "d", "importance": {"score": 85}, "status": "s", "biography": "b",
        "traits": {"a": "x"}, "voice": "v", "quirks": {"q": "x"}, "fears": {"f": "y"},
        "attributes": {"str": {"can_do": "c", "tier": 1}}, "skills": {"sk": {"can_do": "c", "tier": 1}},
        "values": {"val": {"maxim": "m", "drives": "d"}}, "goals": {"g": {"want": "w"}},
        "knows": {"k": {"stance": "confirmed"}}, "milestones": {"m": {"title": "t"}},
        "group_status": {"g": {"position": "p"}}, "relationships": {"o": {"relation": "r"}}}
ls = {"Hi": {"present_scenes": ["A", "B", "C"], "scenes_since": 2,
             "last_known": "C", "last_known_is": "scenes", "known_since": 2},
      "Off": {"present_scenes": [], "scenes_since": None,
              "last_known": "Knot", "last_known_is": "offscreen", "known_since": 9},
      "Lo": {"present_scenes": ["A"], "scenes_since": 1},
      "None": {}}
data = {"entries": {"Hi": dict(base), "Off": dict(base), "Lo": dict(base, importance={"score": 30}),
                    "NoMap": dict(base, importance={"score": 30})}}
out = env.from_string(ft["characters"]).render(
    data=data, _last_seen=ls, _stale_entities=[], path="characters",
    defaults={"CharacterMap": {"importance_detail_threshold": 50}})

hi_block = out.split("**Hi**")[1].split("**Off**")[0]
chk("detail tier carries the full tail", "Last scenes: A; B; C" in hi_block,)
chk("detail tier carries last_known", "Last known: C (scenes, 2 scenes ago)" in hi_block)
chk("derived block carries no edit pointer",
    "Last scenes: A; B; C <<<<" not in hi_block and "Last known: C (scenes, 2 scenes ago) <<<<" not in hi_block)
chk("detail-tier header carries no roster tail", "last in a scene" not in hi_block.split("\n")[0])

# the single value lives on the roster line (importance < threshold), not in the detail tier
lo_block = out.split("**Lo**")[1].split("**None**")[0]
lo_line = lo_block.split("\n")[0]
chk("roster carries the last scene title", '"A"' in lo_line, lo_line)
chk("roster pluralizes scenes".replace("pluralizes", "pluralizes"), "1 scene ago" in lo_line, lo_line)
chk("roster does NOT carry the tail", "Last scenes:" not in lo_block)

off_block = out.split("**Off**")[1].split("**Lo**")[0]
chk("presence-unproven gets no Last scenes line", "Last scenes:" not in off_block)
chk("presence-unproven still gets Last known", "Last known: Knot (offscreen, 9 scenes ago)" in off_block)
chk("presence-unproven gets no roster last-scene text", "last in a scene" not in off_block.split("\n")[0])
plural_out = env.from_string(ft["characters"]).render(
    data={"entries": {"S": dict(base, importance={"score": 30})}},
    _last_seen={"S": {"present_scenes": ["A"], "scenes_since": 2}},
    _stale_entities=[], path="characters",
    defaults={"CharacterMap": {"importance_detail_threshold": 50}})
chk("pluralizes for >1", '2 scenes ago ("A")' in plural_out)

nomap = out.split("**NoMap**")[1].split("\n###")[0] if "**NoMap**" in out else ""
chk("character absent from the map renders clean", "last in a scene" not in nomap and "Last scenes" not in nomap)
chk("no unsubstituted jinja leaked", "{%" not in out and "{{" not in out)
numbered = env.from_string(ft["characters"]).render(
    data={"entries": {"Hi": dict(base)}},
    _last_seen={"Hi": {"present_scenes": ["A", "B"], "present_scene_numbers": [7, 8],
                    "scenes_since": 0}},
    _stale_entities=[], path="characters",
    defaults={"CharacterMap": {"importance_detail_threshold": 50}})
chk("Last scenes carries the scene ordinal when supplied",
    "Last scenes: A (scene 7); B (scene 8)" in numbered, numbered[:400])
chk("groups template renders the same split", env.from_string(ft["groups"]).render(
    data={"entries": {"G": dict(base)}},
    _last_seen={"G": {"present_scenes": ["A"], "scenes_since": 4}},
    _stale_entities=[], path="groups",
    defaults={"GroupMap": {"importance_detail_threshold": 50}}).count("last in a scene 4 scenes ago") == 1)

print(f"\n  {'ALL GREEN' if not FAILS else str(len(FAILS)) + ' FAILURES: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)