"""Hermetic checks for the new-entry ledger rendered into branch-update prompts.

Two sources feed one prompt block:
  - the subject's own add_new mints this pass (`_new_entry_names`)
  - every mints ledgered earlier in the same turn (`_turn_new_entries`), which is
    what lets a later subject reference an earlier subject's new entries without
    reordering the subjects map.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.prompts import Prompts  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.utils.formatting import format_str_or_jinja  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

NOSCHEMA = REPO / "user_data/example/schemas/subjects_schema_noschema.json"
sp = SchemaParser(str(NOSCHEMA), include_descriptions=True)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def prompts(new_entry_names=None, turn_new_entries=None):
    turn = DataTurn(
        summarizer=None, exchange=("u", "a"), custom_state={}, history_path=None,
        schema_parser=sp, all_subjects_data={}, phase_manager=None,
        new_entry_names=new_entry_names or {},
        turn_new_entries=turn_new_entries or {},
    )
    return Prompts(turn, None, None)


# --- the subject's own mints ---------------------------------------------------------------
line = prompts({"characters.entries": {"the fire-maker"}})._new_entries_line("characters.entries")
chk("own mint renders", line == "New entries added this turn: the fire-maker", repr(line))
chk("lookup is granularity-independent",
    prompts({"characters.entries": {"x"}})._new_entries_line("characters") != "")

# --- cross-subject mints -------------------------------------------------------------------
p = prompts({"characters.entries": {"the fire-maker"}},
            {"knowledge": {"bran_gale_lit_ember", "hakari_twins_unlit"}})
line = p._new_entries_line("characters.entries")
chk("own mint listed first", line.startswith("New entries added this turn: the fire-maker"), repr(line))
chk("earlier subject's mints are tentative",
    "New entries in knowledge this turn (tentative): bran_gale_lit_ember, hakari_twins_unlit" in line,
    repr(line))
chk("tentative block is labelled tentative, not asserted", "tentative" in line)

# --- own subject must not be repeated as tentative ------------------------------------------
line = prompts({"knowledge.entries": {"a_slug"}}, {"knowledge": {"a_slug"}})._new_entries_line("knowledge.entries")
chk("own subject is not duplicated into the tentative list",
    line == "New entries added this turn: a_slug", repr(line))

# --- empty paths ---------------------------------------------------------------------------
for label, new, led in (
    ("no mints at all", {}, {}),
    ("empty set", {"characters.entries": set()}, {}),
    ("ledger empty", {"characters.entries": {"x"}}, {"knowledge": set()}),
):
    out = prompts(new, led)._new_entries_line("characters.entries")
    expect_empty = label != "ledger empty"
    chk(f"{label} -> {'collapses' if expect_empty else 'renders own'}",
        (out == "") if expect_empty else (out != ""), repr(out))

# --- the template block collapses so static prompts stay byte-identical ---------------------
ctx = {"schema_class": "Character", "path": "", "options": [], "example_json": "{}",
       "value": {}, "name1": "user", "name2": "Kira", "branch_name": "characters.entries.S",
       "keys": [], "branch_list": "", "enum_constraints": {}}
for d in ("Character", "Group", "Element", "Knowledge", "SceneState", "StoryEvents",
          "OffscreenEvents", "Scenes", "Arc", "Chapter", "Objective", "GeneralInfo"):
    tmpl = sp.definitions[d].defaults["branch_update_prompt_template"]
    on = format_str_or_jinja(tmpl, **{**ctx, "schema_class": d, "new_entries": "New entries added this turn: x"})
    off = format_str_or_jinja(tmpl, **{**ctx, "schema_class": d, "new_entries": ""})
    chk(f"{d}: renders the block when mints exist", "New entries added this turn: x" in on)
    chk(f"{d}: emits nothing when there are none", "New entries" not in off)

# --- every branch-update template renders the ledger --------------------------------------
update_templates = [
    name for name, cls in sp.definitions.items()
    if (cls.defaults or {}).get("branch_update_prompt_template")
]
missing = [name for name in update_templates if "new_entries" not in sp.definitions[name].defaults["branch_update_prompt_template"]]
chk("every branch-update template references new_entries", not missing, str(missing))

# --- truncation cap ------------------------------------------------------------------------
line = prompts({"characters.entries": {f"n{i:02d}" for i in range(55)}})._new_entries_line("characters")
chk("caps the list and says how many are hidden", "... (15 more)" in line, repr(line[-40:]))

print(f"\n{len(FAILS)} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
