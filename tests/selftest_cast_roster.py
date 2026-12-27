"""Hermetic checks for the cast roster, the scene-prompt ledger line and the
provisional-cast marker in the writer's current-scene block.

- `_cast_roster` renders the retrieval-filtered roster of the cast subjects with
  the authored `now.who` cast marked "(in current scene)".
- `now_update_prompt_template` / `scene_start_update_prompt_template` carry the
  roster slot and the `{% if new_entries %}` ledger line (the two templates that
  write the cast were the only branch-update prompts without it).
- `current_scene_now` marks a cast name that resolves to no entry key
  "(no entry yet)" via the `_cast_provisional` render context.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.prompts import Prompts  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.rag.structured_rag.context_retriever import RetrievalContext  # noqa: E402
from extensions.dayna_ss.utils.formatting import format_str_or_jinja  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

NOSCHEMA = REPO / "user_data/example/schemas/subjects_schema_noschema.json"
sp = SchemaParser(str(NOSCHEMA), include_descriptions=True)
configure_subject_names(sp)
FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def prompts(ctx):
    summarizer = type("S", (), {"last": type("L", (), {"context": (ctx, None, 0, [])})()})()
    turn = DataTurn(
        summarizer=summarizer, exchange=("u", "a"), custom_state={}, history_path=None,
        schema_parser=sp, all_subjects_data={}, phase_manager=None,
    )
    return Prompts(turn, None, None)


# --- _cast_roster ---------------------------------------------------------------------------
ctx = RetrievalContext(
    current_scene={"now": {"who": {
        "characters": [{"name": "Kira Hakari"}, {"name": "the Examiner"}],
        "elements": [{"name": "Ember-stone"}],
    }}},
    scene_entities={
        "characters": {"Kira Hakari", "Hesper Lowe", "Examiner"},
        "elements": {"Ember-stone", "tallow stub"},
        "groups": set(),
    },
)
roster = prompts(ctx)._cast_roster()
chk("character line rendered", "- characters: " in roster, repr(roster))
chk("cast member marked", "Kira Hakari (in current scene)" in roster, repr(roster))
chk("article/case-insensitive cast mark", "Examiner (in current scene)" in roster, repr(roster))
chk("non-cast roster entry unmarked",
    "Hesper Lowe" in roster and "Hesper Lowe (in current scene)" not in roster, repr(roster))
chk("element line rendered and marked", "Ember-stone (in current scene)" in roster, repr(roster))
chk("empty subject skipped", "groups:" not in roster, repr(roster))
chk("no context -> empty roster", prompts(RetrievalContext())._cast_roster() == "")

big = RetrievalContext(
    current_scene={},
    scene_entities={"characters": {f"char {i}" for i in range(45)}},
)
big_roster = prompts(big)._cast_roster()
chk("roster capped at 40 with a count", "(5 more)" in big_roster, big_roster[-80:])

# --- scene templates carry the roster slot and the ledger line ------------------------------
sceneagg = json.loads((REPO / "user_data/example/schemas/subjects_schema_sceneagg.json").read_text())
defaults = sceneagg["definitions"]["CurrentScene"]["defaults"]
for key in ("now_update_prompt_template", "scene_start_update_prompt_template"):
    t = defaults[key]
    chk(f"{key} has the roster slot", "{{ cast_roster }}" in t)
    chk(f"{key} has the new_entries ledger", "{% if new_entries %}{{ new_entries }}" in t)
    rendered = format_str_or_jinja(
        t, cast_roster="- characters: Kira Hakari (in current scene)",
        new_entries="New entries added this turn: the girl", branch_name="current_scene",
        schema_class="CurrentScene", example_json="{}", current_message_node="2_1_1",
    )
    chk(f"{key} renders the roster", "Kira Hakari (in current scene)" in rendered)
    chk(f"{key} renders the ledger line", "New entries added this turn: the girl" in rendered)
    rendered_empty = format_str_or_jinja(
        t, cast_roster="- characters: Kira Hakari", new_entries="",
        branch_name="current_scene", schema_class="CurrentScene", example_json="{}",
        current_message_node="2_1_1",
    )
    chk(f"{key} omits the ledger line when empty", "New entries added this turn" not in rendered_empty)

# --- provisional marker in current_scene_now -----------------------------------------------
ft = json.loads((REPO / "user_data/example/format_templates.json").read_text())
tmpl = ft["current_scene_now"]
_state = {"location": "yard"}
scene = {"now": {
    "who": {
        "characters": [{"name": "the man beside it", "state": _state}, {"name": "Kira Hakari", "state": _state}],
        "groups": [],
        "elements": [{"name": "stone basin", "state": _state}],
    },
    "when": {"date": "N/A", "time": "Morning", "specific_time": "N/A"},
    "where": "yard",
}}
rendered = format_str_or_jinja(tmpl, data=scene, path="current_scene", _cast_provisional={"the man beside it", "stone basin"})
chk("provisional character marked", "- [0] the man beside it (no entry yet)" in rendered, rendered)
chk("resolved character unmarked", "- [1] Kira Hakari\n" in rendered or "- [1] Kira Hakari " in rendered, rendered)
chk("provisional element marked", "- [0] stone basin (no entry yet)" in rendered, rendered)
rendered_clean = format_str_or_jinja(tmpl, data=scene, path="current_scene")
chk("no marker when nothing provisional", "(no entry yet)" not in rendered_clean, rendered_clean)

# --- RetrievalContext field -----------------------------------------------------------------
chk("RetrievalContext.cast_provisional defaults to {}", RetrievalContext().cast_provisional == {})

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
