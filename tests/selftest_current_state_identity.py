"""Hermetic checks that the per-entry current_state update prompts name the entry.

The prompt body is only the state object ({hp, stamina, conditions}) — nothing in it identifies
which entry it belongs to. In s154 the model rewrote `characters.entries.Orrel Vance.current_state`
with Kira/Soren's conditions (shared_perception, grit_cracked_knuckles, forearm_shaking), which
the judge flagged as contradicted state for 4 turns until the engine removed them.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.utils.formatting import format_str_or_jinja  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCHEMA = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCHEMA), include_descriptions=True)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


ENTRY = "characters.entries.Orrel Vance"
ctx = {"schema_class": "CharacterCurrentState", "enum_constraints": {}, "example_json": "{}", "value": {},
       "branch_name": ENTRY, "item_name": ENTRY, "field_name": "current_state", "keys": ["characters", "entries", "Orrel Vance"]}

for cls_name, prefix in (
    ("CharacterCurrentState", "characters.entries.Orrel Vance"),
    ("GroupCurrentState", "groups.entries.The Pale Choir"),
    ("ElementCurrentState", "elements.entries.ring sand"),
):
    tpl = sp.definitions[cls_name].defaults["update_prompt_template"]
    chk(f"{cls_name}: template names the entry", "{{ branch_name }}" in tpl)
    out = format_str_or_jinja(tpl, **{**ctx, "schema_class": cls_name, "branch_name": prefix, "item_name": prefix})
    chk(f"{cls_name}: rendered prompt carries the entry path", prefix in out, out[:120])
    chk(f"{cls_name}: forbids copying another entry's conditions",
        "Never copy a condition" in out, out[:200])

print(f"\n{len(FAILS)} failing")
sys.exit(1 if FAILS else 0)
