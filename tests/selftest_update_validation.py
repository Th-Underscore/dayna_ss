"""Hermetic checks that a schema-invalid update value is rejected, not accepted.

`_generate_field_update` validates a parsed value against the target schema and retries; when the
retries were exhausted it used to accept the invalid value anyway ("accepting dict with warnings"),
which is how a flat `{"name": ..., "location": ...}` cast entry (missing `state`) reached the stored
scene state and crashed the `current_scene` render template. Container-typed fields (`list[X]`,
`dict[str, X]`) skipped validation entirely; they now validate their items against `X`.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.updates import Updates  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


class _PM:
    def __init__(self):
        self.warns: list[str] = []

    def __getattr__(self, _name):
        return lambda *a, **k: None

    def warn_step(self, *a, **k):
        self.warns.append(" ".join(str(x) for x in a))


class _Prompts:
    def _create_update_prompt(self, **kwargs):
        return "prompt"

    def _context_restatement(self, *a, **k):
        return ""


class _Summarizer:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0
        self.last = type("_Last", (), {"schema_parser": sp})()

    def generate_with_sse(self, *a, **k):
        self.calls += 1
        return json.dumps(self.payload), False


def make_updates(payload):
    pm = _PM()
    summ = _Summarizer(payload)
    turn = DataTurn(
        summarizer=summ,
        exchange=("u", "a"),
        custom_state={},
        history_path=None,
        schema_parser=sp,
        all_subjects_data={},
        phase_manager=pm,
    )
    updates = Updates(turn, _Prompts(), lambda *a, **k: None, lambda *a, **k: [])
    return updates, summ, pm


def call(u, current, expected_type, target_schema, field_name="characters"):
    return u._generate_field_update(
        item_name_prefix="current_scene.now.who",
        field_name=field_name,
        current_value=current,
        formatted_data=None,
        prompt_template_str="tpl",
        expected_type=expected_type,
        target_schema_or_type=target_schema,
    )


SCENE_CHARACTER = sp.definitions["SceneCharacter"]
VALID_ENTRY = {"name": "Kira Hakari", "state": {"location": "The ring", "wearing": [], "carrying": [], "mood": "tense"}}
FLAT_ENTRY = {"name": "Kira Hakari", "location": "The ring"}
LIST_TYPE = sp.definitions["SceneWho"].get_field("characters").type

# --- complex branch: the value is validated against the schema class ----------------------
u, s, pm = make_updates(FLAT_ENTRY)
out = call(u, VALID_ENTRY, SCENE_CHARACTER, SCENE_CHARACTER, field_name="0")
chk("invalid flat entry keeps the previous value", out == VALID_ENTRY, str(out)[:120])
chk("invalid flat entry is retried max_retries + 1 times", s.calls == 3, f"calls={s.calls}")
chk("validation failure is warned", any("Unexpected field 'location'" in w for w in pm.warns), str(pm.warns)[:160])

u, s, pm = make_updates(VALID_ENTRY)
out = call(u, {}, SCENE_CHARACTER, SCENE_CHARACTER, field_name="0")
chk("valid entry is accepted", out == VALID_ENTRY, str(out)[:120])
chk("valid entry takes one call", s.calls == 1, f"calls={s.calls}")

# --- list branch: items are validated against the declared item schema --------------------
u, s, pm = make_updates([FLAT_ENTRY])
out = call(u, [VALID_ENTRY], LIST_TYPE, LIST_TYPE)
chk("invalid list item keeps the previous list", out == [VALID_ENTRY], str(out)[:120])
chk("invalid list item is retried max_retries + 1 times", s.calls == 3, f"calls={s.calls}")
chk("list item error names the index", any("[0]" in w for w in pm.warns), str(pm.warns)[:160])

u, s, pm = make_updates([VALID_ENTRY])
out = call(u, [], LIST_TYPE, LIST_TYPE)
chk("valid list is accepted", out == [VALID_ENTRY], str(out)[:120])
chk("valid list takes one call", s.calls == 1, f"calls={s.calls}")

# --- dict branch: values are validated against the declared value schema ------------------
DICT_TYPE = dict[str, SCENE_CHARACTER]
u, s, pm = make_updates({"Kira Hakari": FLAT_ENTRY})
out = call(u, {"Kira Hakari": VALID_ENTRY}, DICT_TYPE, DICT_TYPE)
chk("invalid dict value keeps the previous dict", out == {"Kira Hakari": VALID_ENTRY}, str(out)[:120])
chk("invalid dict value is retried max_retries + 1 times", s.calls == 3, f"calls={s.calls}")

u, s, pm = make_updates({"Kira Hakari": VALID_ENTRY})
out = call(u, {}, DICT_TYPE, DICT_TYPE)
chk("valid dict is accepted", out == {"Kira Hakari": VALID_ENTRY}, str(out)[:120])
chk("valid dict takes one call", s.calls == 1, f"calls={s.calls}")

# --- a plain dict field validated against its own schema class ---------------------------
u, s, pm = make_updates({"status": "at the ring"})
out = call(u, {"old": {"relation": "knows"}}, dict, sp.definitions["Character"], field_name="relationships")
chk("invalid dict against a schema class keeps the previous value", out == {"old": {"relation": "knows"}}, str(out)[:120])

print(f"\n{len(FAILS)} failing")
sys.exit(1 if FAILS else 0)
