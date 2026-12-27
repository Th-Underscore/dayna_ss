"""Checks for the generated FIELD PATHS block (schema-walked path forms per class).

The static PATH TYPES prose can only give generic examples; a wrong one (a map field
offered as the list example) is what produced the `events.-` / `learned.-` rejections
in s164. This block is generated from the class being edited, so the shape shown is
always that class's.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.prompts import Prompts  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.utils.formatting import format_str_or_jinja  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
CHAR = sp.definitions["Character"]
ELEMENT = sp.definitions["Element"]
GROUP = sp.definitions["Group"]
KNOWLEDGE = sp.definitions["Knowledge"]

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


turn = DataTurn(
    summarizer=None, exchange=("", ""), custom_state={}, history_path=None,
    schema_parser=sp, phase_manager=None, all_subjects_data={}, turn_new_entries={},
)
prompts = Prompts(turn, None, None)


def forms(cls):
    return {(p, k): f for p, k, f in sp.get_field_path_forms(cls)}


# --- the walk classifies each container correctly --------------------------------------------
char_forms = forms(CHAR)
chk("a map field is a map with the '<key>' form",
    ("traits", "map") in char_forms and char_forms[("traits", "map")] == "traits.<key>", str(char_forms.get(("traits", "map"))))
chk("a list field is a list with the index and '-' forms",
    ("aliases", "list") in char_forms and "aliases.0" in char_forms[("aliases", "list")]
    and "aliases.-" in char_forms[("aliases", "list")], str(char_forms.get(("aliases", "list"))))
chk("a map of lists yields both lines (map, then list at <key>)",
    ("relationships", "map") in char_forms and ("relationships.<key>", "list") in char_forms,
    str(sorted(k for k in char_forms if k[0].startswith("relationships"))))
chk("the list inside a map of lists accepts '-'",
    "relationships.<key>.-" in char_forms[("relationships.<key>", "list")],
    str(char_forms.get(("relationships.<key>", "list"))))
chk("the entry inside that list is an object",
    ("relationships.<key>.<index>", "object") in char_forms,
    str(sorted(k for k in char_forms if k[0].startswith("relationships"))))
chk("an object field is an object listing its children",
    ("importance", "object") in char_forms and ".score" in char_forms[("importance", "object")],
    str(char_forms.get(("importance", "object"))))
chk("a nested container inside an object is emitted",
    ("current_state.conditions", "map") in char_forms,
    str(sorted(k for k in char_forms if k[0].startswith("current_state"))))

elem_forms = forms(ELEMENT)
chk("Element events is a map, not a list",
    ("events", "map") in elem_forms and not any(k == ("events", "list") for k in elem_forms),
    str(sorted(k for k in elem_forms if k[0].startswith("events"))))
chk("Element relationships is a map of objects (no list inside)",
    ("relationships.<key>", "object") in elem_forms
    and not any(k == ("relationships.<key>", "list") for k in elem_forms),
    str(sorted(k for k in elem_forms if k[0].startswith("relationships"))))

chk("private fields are not offered",
    not any(str(p).startswith("_") or "._" in str(p) for p, _ in char_forms),
    str([p for p, _ in char_forms if "_" in str(p)][:5]))

# --- the rendered block ----------------------------------------------------------------------
block = prompts._field_types_block(CHAR)
chk("the block is headed and states the map rule",
    block.startswith("FIELD PATHS") and "never '-' or an index" in block, block[:200])
chk("the block carries the class's own lines",
    "  traits: map -> traits.<key>" in block and "  aliases: list -> aliases.0 … aliases.- (append)" in block,
    block[:400])
chk("a class with no container fields yields no block",
    prompts._field_types_block(None) == "" and prompts._field_types_block(sp.definitions["Importance"]) == "",
    str(prompts._field_types_block(sp.definitions["Importance"]))[:120])
chk("the Knowledge block names the entries map",
    "entries: map -> entries.<key>" in prompts._field_types_block(KNOWLEDGE))

import extensions.dayna_ss.agents.data_summarizer.prompts as prompts_mod  # noqa: E402

import inspect  # noqa: E402

chk("the field_types kwarg is wired into format_kwargs",
    '"field_types": lambda' in inspect.getsource(Prompts._create_update_prompt))

_orig_cap = prompts_mod._FIELD_TYPES_CAP
prompts_mod._FIELD_TYPES_CAP = 3
capped = prompts._field_types_block(CHAR)
prompts_mod._FIELD_TYPES_CAP = _orig_cap
chk("the block is capped and says how many lines were withheld",
    capped.count("\n  ") == 4 and "more)" in capped and "  ... (" in capped, capped)

# --- every branch-update template carries and renders the hook ------------------------------
missing = []
rendered_missing = []
for tpl_name, d in sp.definitions.items():
    tpl = (getattr(d, "defaults", None) or {}).get("branch_update_prompt_template")
    if not tpl:
        continue
    if "{% if field_types %}" not in tpl:
        missing.append(tpl_name)
        continue
    rendered = format_str_or_jinja(
        tpl, schema_class=tpl_name, enum_constraints=[], dynamic_options="", field_types=block,
        example_json={}, value={}, branch_name="x", keys=["entries", "X"], new_entries="",
        exchange="", user_input="", output="", scene_recap="", scene_events="", name1="a",
        name2="b", cast_roster="", branch_list="", other_branch_lists="", item_name="x",
    )
    if "FIELD PATHS" not in rendered:
        rendered_missing.append(tpl_name)
chk("every branch-update template carries the hook", not missing, str(missing))
chk("every branch-update template renders the block", not rendered_missing, str(rendered_missing))

rendered_empty = format_str_or_jinja(
    CHAR.defaults["branch_update_prompt_template"], schema_class="Character", enum_constraints=[],
    dynamic_options="", field_types="", example_json={}, value={}, branch_name="x",
    keys=["entries", "X"], new_entries="", exchange="", user_input="", output="", scene_recap="",
    scene_events="", name1="a", name2="b", cast_roster="", branch_list="",
    other_branch_lists="", item_name="x",
)
chk("an empty block renders nothing", "FIELD PATHS" not in rendered_empty)

print(f"\n{len(FAILS)} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
