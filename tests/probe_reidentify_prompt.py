"""Probe: does the reidentify gate prompt actually render with the entry substituted?

Hermetic: builds a DataSummarizer via __new__ against a real run snapshot + the
sceneagg schema, then renders the schema-owned `reidentify_query_prompt_template`
the way `_reidentify_check` does.

Expected if correct: the rendered prompt names the proposed entry, the candidate
entry and the candidate's scalar identity fields, and carries no raw Jinja
markers. Expected if broken: `{{ entry_name }}`/`{{ candidate }}` survive into
the prompt, or the candidate's data section is empty.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dayna_ss.agents.data_summarizer.prompts import DSPromptsMixin
from dayna_ss.agents.data_summarizer.reidentify import DSReidentifyMixin
from dayna_ss.utils.schema_parser import SchemaParser

SCHEMA = "user_data/example/schemas/subjects_schema_sceneagg.json"
SNAP = sorted(
    Path("benchmarks/runs/shounen_adventure__f5a98324").glob("turn_*"),
    key=lambda p: int(p.name.split("_")[1]),
)[-1] / "state_snapshot"
PROPOSED = "Master Vance"
CANDIDATE = "Master Orrel Vance"


def main() -> int:
    entries = json.load(open(SNAP / "characters.json", encoding="utf-8"))["entries"]
    candidate_entry = entries.get(CANDIDATE)
    if candidate_entry is None:
        # Fall back to any populated entry so the probe still exercises rendering.
        candidate_entry = next((v for v in entries.values() if isinstance(v, dict) and v), {})
        print(f"note: '{CANDIDATE}' not in this snapshot; using {sorted(candidate_entry)[:4]}")
    data = {"entries": entries}

    sp = SchemaParser(SCHEMA)
    root = sp.get_subject_class("characters")
    entries_field = [f for f in root.get_fields() if f.name == "entries"][0]
    branch_class = entries_field.type
    defaults = branch_class.defaults or {}
    template = defaults.get("reidentify_query_prompt_template")
    print("gate template declared on:", branch_class.name, "|", "found" if template else "MISSING")

    p = DSPromptsMixin.__new__(DSPromptsMixin)
    p.schema_parser = sp
    p._config = {}
    p._get_relevance_names = lambda item_name: {CANDIDATE, PROPOSED}
    p._scene_present_names = lambda item_name: set()
    p._other_subject_entries = lambda *a, **k: ""
    _CS = {"name1": "Soren", "name2": "Kira", "context": "", "history": {"internal": []}}

    class _Last:
        state = _CS

    class _Sum:
        last = _Last()

        @staticmethod
        def format_dialogue(state, hist):
            return "\n".join(f"{u}: {r}" for u, r in hist)

    p.summarizer = _Sum()
    p.custom_state = _CS
    p.user_input = "The examiner stepped forward."
    p.output = ""
    p.real_history = []
    p.history = []
    p.config = {}
    p.all_subjects_data = {"characters": {"entries": entries}, "events": {}, "current_scene": {}}

    formatted = type("F", (), {})()
    formatted.data = {"characters": {"entries": entries}}

    brief = DSReidentifyMixin._brief_entry_view(p, candidate_entry)
    print(f"candidate brief view ({len(brief)} chars): {brief[:180]!r}")

    try:
        out = p._create_update_prompt(
            item_name="characters",
            field_name="",
            formatted_data=formatted,
            prompt_template_str=template,
            target_schema_or_type=branch_class,
            entry_name=PROPOSED,
            candidate=CANDIDATE,
            candidate_data=brief,
            keys=["characters", "entries"],
        )
    except Exception as e:
        print(f"RENDER FAILED: {type(e).__name__}: {e}")
        return 1

    checks = {
        "proposed name substituted": PROPOSED in out,
        "candidate name substituted": CANDIDATE in out,
        "no raw entry_name marker": "{{ entry_name }}" not in out,
        "no raw candidate marker": "{{ candidate }}" not in out,
        "no raw candidate_data marker": "{{ candidate_data }}" not in out,
        "candidate data rendered": bool(brief) and brief[:60] in out,
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"\nrendered prompt: {len(out)} chars")
    print(out[:600])
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())