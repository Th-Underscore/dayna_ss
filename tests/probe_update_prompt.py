"""Probe: does the branch_update prompt actually show the LLM the entry's
description before an update? Hermetic: builds a DataSummarizer via __new__
against the real s610 snapshot + schema parser, stubs the relevance lookup.

Expected if the prompt is correct: the rendered 'Current data' section contains
the entry's description and status verbatim.
Expected if the relevance filter misfires on per-entry calls: the section shows
only underscore keys (or nothing), i.e. the LLM updates a blind entry.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dayna_ss.agents.data_summarizer.prompts import DSPromptsMixin
from dayna_ss.utils.schema_parser import SchemaParser

SNAP = sorted(
    Path("benchmarks/runs/shounen_adventure__a9504f29").glob("turn_*"),
    key=lambda p: int(p.name.split("_")[1]),
)[-1] / "state_snapshot"
SCHEMA = "user_data/example/schemas/subjects_schema_sceneagg.json"

chars = json.load(open(SNAP / "characters.json", encoding="utf-8"))["entries"]
# an entry with underscore fields (stamped nodes/history) and one without
with_underscore = next(
    (v for v in chars.values() if isinstance(v, dict) and any(k.startswith("_") for k in v)),
    None,
)
plain = next(
    (v for v in chars.values() if isinstance(v, dict) and not any(k.startswith("_") for k in v)),
    None,
)
print("entry-with-underscore keys:", sorted(with_underscore.keys())[:8] if with_underscore else "none")
print("plain entry keys:          ", sorted(plain.keys())[:8] if plain else "none")

sp = SchemaParser(SCHEMA)
p = DSPromptsMixin.__new__(DSPromptsMixin)
p.schema_parser = sp
p._config = {}

# stub the relevance lookup the way a live per-entry call would see it:
# names of OTHER relevant entities, never field names
p._get_relevance_names = lambda item_name: {"Kira", "Soren", "ring-glass"}

class _Last:
    state = {"context": "", "history": {"internal": []}}
class _Sum:
    last = _Last()

    @staticmethod
    def format_dialogue(state, hist):
        return "\n".join(f"{u}: {r}" for u, r in hist)

p.summarizer = _Sum()
p.custom_state = {"context": "", "history": {"internal": []}}
p.user_input = "Soren gritted his teeth and pushed forward."
p.output = ""
p.real_history = []
p.history = []
p.config = {}
_CS = {"name1": "Soren", "name2": "Kira", "context": "", "history": {"internal": []}}
p.custom_state = _CS
p.summarizer.last.state = _CS
p.all_subjects_data = {"characters": {"entries": {}}, "events": {}, "current_scene": {}}
p.formatted_data = None
p._scene_present_names = lambda item_name: set()
p._other_subject_entries = lambda *a, **k: ""

synthetic = dict(plain or {})
synthetic["_history"] = [{"path": "status", "old": "x", "new": "y"}]
synthetic["_message_node"] = "12_1_1"

for label, entry in (
    ("plain entry (no underscore keys)", plain),
    ("SYNTHETIC entry WITH underscore keys", synthetic),
):
    if entry is None:
        continue
    formatted = type("F", (), {})()
    formatted.data = {"characters": {"entries": {"Hesper Lowe": entry}}}
    for name in ("Kira", "Soren"):
        formatted.data["characters"]["entries"][name] = {}
    tpl = json.load(open("user_data/example/format_templates.json", encoding="utf-8"))  # unused; template lives in schema
    schema = json.load(open(SCHEMA, encoding="utf-8"))
    tpl_str = schema["definitions"]["Character"]["defaults"]["branch_update_prompt_template"]
    try:
        out = p._create_update_prompt(
            item_name="characters",
            field_name="",
            formatted_data=formatted,
            prompt_template_str=tpl_str,
            target_schema_or_type=sp.definitions.get("Character"),
            keys=["characters", "entries", "Hesper Lowe"],
        )
    except Exception as e:
        print(f"{label}: call failed: {type(e).__name__}: {e}")
        out = ""
    desc_val = entry.get("description")
    desc_str = json.dumps(desc_val, ensure_ascii=False) if not isinstance(desc_val, str) else desc_val
    has_desc = bool(desc_str) and desc_str in out
    has_status = bool(entry.get("status")) and str(entry.get("status"))[:60] in out
    print(f"\n=== {label} ===")
    joined = " ".join(desc_val) if isinstance(desc_val, list) else desc_val
    print(f"  description present in prompt: {has_desc} | status present: {has_status} | raw-value-in-prompt: {bool(joined and joined[:60] in out)}")
    if isinstance(desc_val, list):
        print(f"  (legacy list description: {len(desc_val)} parts; exact-dump check failed on formatting)")
    print(f"  prompt carries: {sorted(set(w for w in ('description', 'status', 'traits', '_history', '_message_node') if w in out))}")
    if not has_desc:
        i = out.find("Current data")
        print(f"  >>> Current-data section: {out[i:i+260] if i >= 0 else 'marker not found'}")