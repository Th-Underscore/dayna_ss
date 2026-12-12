"""Convert append-only list[str] chronicle fields to keyed dict[str, str].

Measured on s116: list[str] chronicles grow unbounded because apply_updates
gives a list only two verbs (edit index N, append index N+1), so each turn's
re-narration becomes a new item. Element.events reached 335 items / 128k chars
over 100 turns while Character.milestones stayed at ~10 because a keyed field
must be addressed by a stable key rather than appended to.

Touches both subject schema files; _noschema is regenerated afterwards.
"""
from __future__ import annotations

import json
from pathlib import Path

SCENEAGG = Path("user_data/example/schemas/subjects_schema_sceneagg.json")
NOSCHEMA = Path("user_data/example/schemas/subjects_schema_noschema.json")

# definition name -> list of chronicle fields to convert
TARGETS = {
    "Character": ["traits"],
    "Element": ["traits", "events"],
    "CharacterRelationship": ["events"],
    "CharacterGroupStatus": ["events"],
    "GroupCharacterInfo": ["events"],
    "Group": ["events"],
}


def convert(path: Path) -> int:
    raw = json.loads(path.read_text(encoding="utf-8"))
    defs = raw.get("definitions", raw)
    n = 0
    for cls, fields in TARGETS.items():
        node = defs.get(cls)
        if not node or not isinstance(node, dict):
            print(f"  {path.name}: {cls} ABSENT, skipped")
            continue
        fmap = node.get("fields")
        if not isinstance(fmap, dict):
            continue
        for f in fields:
            old = fmap.get(f)
            if old == "list[str]":
                fmap[f] = "dict[str, str]"
                n += 1
                print(f"  {path.name}: {cls}.{f}: list[str] -> dict[str, str]")
            elif old == "dict[str, str]":
                pass  # already converted
            else:
                print(f"  {path.name}: {cls}.{f} = {json.dumps(old)[:60]} (left as-is)")
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return n


def fix_group_status_template(path: Path) -> bool:
    f = json.loads(path.read_text(encoding="utf-8"))
    t = f.get("characters", "")
    old = "(g_data.events | join('; ')) if g_data.events is iterable and not g_data.events is string else g_data.events"
    new = "((g_data.events.values() | list | join('; ')) if g_data.events is mapping else (g_data.events | join('; ') if g_data.events is iterable and not g_data.events is string else g_data.events))"
    if old not in t:
        return False
    f["characters"] = t.replace(old, new, 1)
    path.write_text(json.dumps(f, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


if __name__ == "__main__":
    total = convert(SCENEAGG)
    total += convert(NOSCHEMA)
    print(f"\n  converted {total} field declarations")
    if fix_group_status_template(Path("user_data/example/format_templates.json")):
        print("  format_templates.json: group_status events render now handles the keyed shape")