"""Flow probe: does the mint path actually reach the reidentify gate, and does a
merge suppress the mint and keep the pointers?

Hermetic — the LLM is stubbed. Drives the real `_detect_and_add_new_entries_to_branch`
with a scripted add_new query ("Master Vance") over real schema + realistic state,
so the wiring itself (filter -> gate -> mint) is exercised rather than assumed.
"""

import copy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dayna_ss.agents.data_summarizer.core import DataSummarizer
from dayna_ss.utils.schema_parser import SchemaParser

SCHEMA = "user_data/example/schemas/subjects_schema_sceneagg.json"

checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if not ok and detail else ""))


class _Ctx:
    relevant_entities = {"character": {"Master Orrel Vance"}}


class _Last:
    state = {"name1": "Soren", "name2": "Kira", "context": "", "history": {"internal": []}}
    context = (_Ctx(), None)
    is_new_scene_turn = True


class _Summarizer:
    last = _Last()
    config = {"max_subject_workers": 1}

    def __init__(self, gate_reply):
        self.gate_reply = gate_reply
        self.calls = []

    @staticmethod
    def format_dialogue(state, hist, offset=0):
        return "\n".join(f"{u}: {r}" for u, r in (hist or []))

    def generate_using_tgwui(self, prompt="", **kwargs):
        self.calls.append(kwargs)
        step = kwargs.get("step_id")
        if step == "add_new_query":
            return '["Master Vance"]', None
        if step == "reidentify":
            return self.gate_reply, None
        raise AssertionError(f"unexpected LLM call: {step}")


def build(entries, events=None, gate_reply=None):
    ds = DataSummarizer.__new__(DataSummarizer)
    sp = SchemaParser(SCHEMA)
    ds.schema_parser = sp
    ds.config = {}
    ds.custom_state = {"name1": "Soren", "name2": "Kira", "context": "", "history": {"internal": []}}
    _Last.state = ds.custom_state
    ds.user_input = "The examiner stepped forward."
    ds.output = ""
    ds.history = []
    ds.real_history = []
    ds.history_path = Path(tempfile.mkdtemp())
    ds.all_subjects_data = {
        "characters": {"entries": entries},
        "events": events or {},
        "current_scene": {"now": {"what": "The Ashen Gate"}, "who": {"characters": ["Master Orrel Vance"]}},
    }
    root = sp.get_subject_class("characters")
    entries_field = [f for f in root.get_fields() if f.name == "entries"][0]
    branch_class = entries_field.type
    ds.summarizer = _Summarizer(gate_reply)
    ds._new_entry_names = {}
    ds._ensure_collabs()
    ds._prompts._scene_present_names = lambda item_name: set()
    ds._prompts._other_subject_entries = lambda *a, **k: ""
    ds._prompts._get_relevance_names = lambda item_name: {"masterorrelvance"}
    ds._prompts._resolve_current_message_node = lambda: "9_1_1"
    ds._updates._generate_validated_entry = lambda prompt=None, schema_class=None, **kw: (
        {"description": "Minted entry", "aliases": [], "status": "new"}, None)
    return ds, sp, branch_class


def formatted_for(entries):
    f = type("F", (), {})()
    f.data = {"characters": {"entries": entries}}
    return f


ENTRY = {
    "description": "Academy examiner",
    "status": "Observing the applicants",
    "aliases": [],
    "relationships": {},
    "knows": {},
}


def run(gate_reply, label):
    entries = {"Master Orrel Vance": copy.deepcopy(ENTRY)}
    ds, sp, branch_class = build(entries, gate_reply=gate_reply)
    formatted = formatted_for(entries)
    data = ds.all_subjects_data["characters"]["entries"]
    try:
        ds._detect_and_add_new_entries_to_branch(
            "characters", data, formatted, branch_class, keys=["characters", "entries"],
        )
    except Exception as e:
        print(f"  ({label}) call raised: {type(e).__name__}: {e}")
    return data, ds


def main():
    # --- arm 1: gate says MERGE, canonical = the existing name -----------------
    data, ds = run("Master Orrel Vance", "merge")
    check("no new entry minted on a merge", "Master Vance" not in data, str(list(data)))
    check("existing entry still present", "Master Orrel Vance" in data)
    check("proposed name recorded as an alias",
          "Master Vance" in (data.get("Master Orrel Vance", {}).get("aliases") or []),
          str(data.get("Master Orrel Vance", {}).get("aliases")))
    check("gate LLM call happened", any(k.get("step_id") == "reidentify" for k in ds.summarizer.calls))

    # --- arm 2: gate says different entities -----------------------------------
    data2, ds2 = run("NO", "mint")
    check("negative verdict proceeds to mint", "Master Vance" in data2, str(list(data2)))
    check("existing entry untouched on a negative verdict",
          data2.get("Master Orrel Vance") == ENTRY or data2["Master Orrel Vance"].get("aliases") == [],
          str(data2.get("Master Orrel Vance", {}).get("aliases")))

    # --- arm 3: canonical is the NEW name (rename) ------------------------------
    data3, ds3 = run("Master Vance", "rename")
    check("rename re-keys the existing entry", "Master Vance" in data3 and "Master Orrel Vance" not in data3,
          str(list(data3)))
    if "Master Vance" in data3:
        aliases = data3["Master Vance"].get("aliases") or []
        check("rename records the losing name once, and never itself",
              aliases.count("Master Orrel Vance") == 1 and "Master Vance" not in aliases, str(aliases))

    # --- arm 4: no collision signal -> normal mint, no gate call ---------------
    entries = {"Kira Hakari": copy.deepcopy(ENTRY)}
    ds4, sp4, bc4 = build(entries)
    ds4.summarizer.gate_reply = "NO"
    f4 = formatted_for(entries)
    data4 = ds4.all_subjects_data["characters"]["entries"]
    ds4._detect_and_add_new_entries_to_branch(
        "characters", data4, f4, bc4, keys=["characters", "entries"],
    )
    check("no collision -> gate is not consulted", not any(k.get("step_id") == "reidentify" for k in ds4.summarizer.calls))
    check("no collision -> entry minted normally", "Master Vance" in data4, str(list(data4)))

    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())