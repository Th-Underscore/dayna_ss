"""Hermetic checks that scene-state prompt templates name the schema's real field paths.

The scene cast entries are `SceneCharacter = {name, state: {location, wearing, carrying, mood}}`,
so the path into a location is `who.characters.0.state.location`. A template example that
teaches the flat `who.characters.0.location` form makes the model write cast entries with no
`state`, and the `current_scene` format template then raises (`'dict object' has no attribute
'state'`) and falls back to a raw JSON dump.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.updates import Updates  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCHEMAS = REPO / "user_data/example/schemas"
SCENEAGG = SCHEMAS / "subjects_schema_sceneagg.json"
NOSCHEMA = SCHEMAS / "subjects_schema_noschema.json"

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


ds = Updates.__new__(Updates)

# (class, template key, path prefix that is relative to that class)
TEMPLATES = [
    ("SceneState", "branch_update_prompt_template", "who."),
    ("CurrentScene", "now_update_prompt_template", "now."),
    ("CurrentScene", "scene_start_update_prompt_template", "start."),
]

sp = SchemaParser(str(SCENEAGG), include_descriptions=True)

for schema_file in (SCENEAGG, NOSCHEMA):
    raw = schema_file.read_text(encoding="utf-8")
    # No flat cast path survives anywhere in the schema (all three templates ship in both files).
    flat = re.findall(r"characters\.0\.(?!state\b)[A-Za-z_]+", raw)
    chk(f"{schema_file.name}: no flat characters.0.<field> path", not flat, str(sorted(set(flat))[:4]))
    for cls_name, tpl_key, _prefix in TEMPLATES:
        tpl = sp.definitions[cls_name].defaults.get(tpl_key) if schema_file == SCENEAGG else None
        if tpl is None:
            tpl = json.loads(raw)["definitions"][cls_name]["defaults"][tpl_key]
        chk(f"{schema_file.name}: {cls_name}.{tpl_key} teaches .state.location",
            ".state.location" in tpl, "missing '.state.location'")

# Every example path a template emits must resolve against the class it is relative to.
for cls_name, tpl_key, _prefix in TEMPLATES:
    cls = sp.definitions[cls_name]
    tpl = cls.defaults[tpl_key]
    paths = re.findall(r'\{\\?"path\\?": \\?"([^"\\]+)', tpl)
    bad = []
    for path in paths:
        kind, _ = ds._resolve_path_kind(path.split("."), cls)
        if kind is None:
            bad.append(path)
    chk(f"{cls_name}.{tpl_key}: every example path resolves in the schema",
        bool(paths) and not bad, f"unresolved: {bad}")

# The scene-start instruction that writes the cast list must show the nested state object.
scene_start = sp.definitions["CurrentScene"].defaults["scene_start_update_prompt_template"]
chk("scene_start cast list example nests state",
    '"state": {"location"' in scene_start or '\\"state\\": {\\"location\\"' in scene_start,
    scene_start[scene_start.find("start.who.characters"):][:120])

# The flat form is rejected by the path resolver (guards the test itself).
kind, _ = ds._resolve_path_kind(["who", "characters", "0", "location"], sp.definitions["SceneState"])
chk("flat who.characters.0.location does not resolve", kind is None, f"kind={kind}")
kind, _ = ds._resolve_path_kind(["who", "characters", "0", "state", "location"], sp.definitions["SceneState"])
chk("nested who.characters.0.state.location resolves", kind == "field", f"kind={kind}")

# The scene-state examples must show the whole SceneCharacterState block (all four fields), so
# the model never writes `state: {location}` alone and trips the missing-field validation.
for schema_file in (SCENEAGG, NOSCHEMA):
    data = json.loads(schema_file.read_text(encoding="utf-8"))["definitions"]
    now_t = data["CurrentScene"]["defaults"]["now_update_prompt_template"]
    start_t = data["CurrentScene"]["defaults"]["scene_start_update_prompt_template"]
    ss_t = data["SceneState"]["defaults"]["branch_update_prompt_template"]
    for label, tpl in (("now_update", now_t), ("scene_start_update", start_t)):
        missing = [f for f in ("wearing", "carrying", "mood") if f'"{f}"' not in tpl]
        chk(f"{schema_file.name}: {label} example declares wearing/carrying/mood", not missing, str(missing))
    chk(f"{schema_file.name}: now_update shows the whole-cast list write",
        '{"path": "now.who.characters", "value": [' in now_t)
    chk(f"{schema_file.name}: scene_start cast line declares wearing/carrying/mood",
        '"wearing": ["<item>"], "carrying": ["<item>"], "mood": "<mood>"' in start_t)
    for label, tpl in (("now_update", now_t), ("scene_start_update", start_t), ("SceneState.branch_update", ss_t)):
        chk(f"{schema_file.name}: {label} requires every character present",
            "EVERY character present" in tpl and "not only the point-of-view" in tpl)

print(f"\n{len(FAILS)} failing")
sys.exit(1 if FAILS else 0)
