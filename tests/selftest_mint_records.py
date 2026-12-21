"""Flow probe: does the mint path understand the typed-record response, and
does identity resolution suppress the mint?

Hermetic — the LLM is stubbed. Drives the real `_detect_and_add_new_entries_to_branch`
with scripted add_new_query replies over the real schema, so the wiring itself
(records -> reidentify -> mint) is exercised rather than assumed.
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

    def __init__(self, query_reply):
        self.query_reply = query_reply
        self.calls = []

    @staticmethod
    def format_dialogue(state, hist, offset=0):
        return "\n".join(f"{u}: {r}" for u, r in (hist or []))

    def generate_using_tgwui(self, prompt="", **kwargs):
        self.calls.append(kwargs)
        step = kwargs.get("step_id")
        if step == "add_new_query":
            return self.query_reply, None
        if step == "reidentify":
            return "NO", None
        raise AssertionError(f"unexpected LLM call: {step}")


def build(entries, query_reply):
    ds = DataSummarizer.__new__(DataSummarizer)
    sp = SchemaParser(SCHEMA)
    ds.schema_parser = sp
    ds.config = {}
    ds.custom_state = {"name1": "Soren", "name2": "Kira", "context": "", "history": {"internal": []}}
    _Last.state = ds.custom_state
    ds.user_input = "Old Ash shoved the slab open."
    ds.output = ""
    ds.history = []
    ds.real_history = []
    ds.history_path = Path(tempfile.mkdtemp())
    ds.all_subjects_data = {
        "characters": {"entries": entries},
        "events": {},
        "current_scene": {"now": {"what": "The Annex door"}, "who": {"characters": ["Old Ash"]}},
    }
    root = sp.get_subject_class("characters")
    entries_field = [f for f in root.get_fields() if f.name == "entries"][0]
    branch_class = entries_field.type
    ds.summarizer = _Summarizer(query_reply)
    ds._new_entry_names = {}
    ds._scene_present_names = lambda item_name: set()
    ds._other_subject_entries = lambda *a, **k: ""
    ds._get_relevance_names = lambda item_name: {"oldash"}
    ds._resolve_current_message_node = lambda: "9_1_1"
    ds._generated = []

    def _gen(prompt=None, schema_class=None, **kw):
        ds._generated.append(prompt)
        return {"description": "Minted entry", "aliases": [], "status": "new"}, None

    # Collaborators read their peers through their own objects, so the stubs
    # go on the collaborator that owns the method.
    ds._ensure_collabs()
    ds._updates._generate_validated_entry = _gen
    ds._reidentify._post_mint_identity_merge = lambda *a, **k: None
    ds._prompts._scene_present_names = ds._scene_present_names
    ds._prompts._other_subject_entries = ds._other_subject_entries
    ds._prompts._get_relevance_names = ds._get_relevance_names
    ds._prompts._resolve_current_message_node = ds._resolve_current_message_node
    return ds, sp, branch_class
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

entry2 = dict(ENTRY, description="A second entry", aliases=[])


def run(query_reply, entries, label):
    ds, sp, branch_class = build(entries, query_reply)
    formatted = formatted_for(entries)
    data = ds.all_subjects_data["characters"]["entries"]
    try:
        ds._detect_and_add_new_entries_to_branch(
            "characters", data, formatted, branch_class, keys=["characters", "entries"],
        )
    except Exception as e:
        print(f"  ({label}) call raised: {type(e).__name__}: {e}")
    return data, ds


def aliases_of(data, key):
    return (data.get(key) or {}).get("aliases") or []


def main():
    # --- 1: typed mixed response: one merge, one mint ---------------------------
    entries = {
        "Old Ash": copy.deepcopy(ENTRY),
        "Bran Gale": dict(copy.deepcopy(ENTRY), knows={"Old Ash": True}),
    }
    data, ds = run(
        '{"Master Orrel Vance": {"type": "reidentify", "value": "Old Ash"}, "Mirelle": {"type": "add_new"}}',
        entries, "typed mixed")
    check("reidentify re-keys the established entry",
          "Master Orrel Vance" in data and "Old Ash" not in data, str(list(data)))
    check("reidentify keeps the entry's data",
          (data.get("Master Orrel Vance") or {}).get("description") == ENTRY["description"],
          str(data.get("Master Orrel Vance")))
    check("reidentify rotates the old key into aliases",
          "Old Ash" in aliases_of(data, "Master Orrel Vance"), str(aliases_of(data, "Master Orrel Vance")))
    check("reidentify never aliases the new key",
          "Master Orrel Vance" not in aliases_of(data, "Master Orrel Vance"),
          str(aliases_of(data, "Master Orrel Vance")))
    check("add_new record still mints", "Mirelle" in data, str(list(data)))
    check("add_new generates exactly once", len(ds._generated) == 1, str(len(ds._generated)))
    check("cross-subject pointers follow the rekey",
          set((data.get("Bran Gale") or {}).get("knows") or {}) == {"Master Orrel Vance"},
          str((data.get("Bran Gale") or {}).get("knows")))

    # --- 2: shorthand "new": "old" means the same merge -------------------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run('{"Master Orrel Vance": "Old Ash"}', entries, "shorthand")
    check("shorthand re-keys", "Master Orrel Vance" in data and "Old Ash" not in data, str(list(data)))
    check("identity resolution generates nothing", len(ds._generated) == 0, str(len(ds._generated)))

    # --- 3: legacy flat array still mints --------------------------------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run('["Teague"]', entries, "legacy array")
    check("legacy array mints", "Teague" in data, str(list(data)))
    check("legacy array leaves the roster untouched", data.get("Old Ash") == ENTRY)
    check("legacy array generates once", len(ds._generated) == 1, str(len(ds._generated)))

    # --- 4: malformed records fail safe to add_new ------------------------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run(
        '{"Teague": {"type": "reidentify"}, "Rowan": {"type": "bogus", "value": "Old Ash"}}',
        entries, "malformed")
    check("record with no value mints", "Teague" in data, str(list(data)))
    check("record with an unknown type mints", "Rowan" in data, str(list(data)))
    check("malformed records never re-key", "Old Ash" in data, str(list(data)))

    # --- 5: value naming no existing entry falls back to minting ----------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run('{"Teague": {"type": "reidentify", "value": "Nobody"}}', entries, "absent value")
    check("absent value target mints the name", "Teague" in data, str(list(data)))
    check("absent value target leaves the roster alone", data.get("Old Ash") == ENTRY)

    # --- 6: both names already entries -> alias merge, no data loss -------------
    entries = {"Old Ash": copy.deepcopy(ENTRY), "Master Orrel Vance": copy.deepcopy(entry2)}
    data, ds = run('{"Master Orrel Vance": {"type": "reidentify", "value": "Old Ash"}}', entries, "pair")
    check("duplicate pair merges by alias, not rekey",
          "Old Ash" in data and "Master Orrel Vance" in data, str(list(data)))
    check("duplicate pair keeps both descriptions",
          data["Old Ash"]["description"] == ENTRY["description"]
          and data["Master Orrel Vance"]["description"] == entry2["description"],
          str([data[k]["description"] for k in data]))
    check("duplicate pair records the other name as an alias",
          "Master Orrel Vance" in aliases_of(data, "Old Ash"), str(aliases_of(data, "Old Ash")))
    check("duplicate pair generates nothing", len(ds._generated) == 0, str(len(ds._generated)))

    # --- 7: empty object is a no-op --------------------------------------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run("{}", entries, "empty object")
    check("empty object mints nothing", list(data) == ["Old Ash"], str(list(data)))
    check("empty object generates nothing", len(ds._generated) == 0, str(len(ds._generated)))

    # --- 8: bare name (not JSON) still uses the lenient path ---------------------
    entries = {"Old Ash": copy.deepcopy(ENTRY)}
    data, ds = run("Teague", entries, "bare name")
    check("bare name mints", "Teague" in data, str(list(data)))

    # --- 9: value naming an ALIAS resolves to the canonical key ------------------
    # s126 measured this: the model re-proposed a resolved identity in the wording
    # the story uses ("the Examiner" for an entry already re-keyed to "Hesper
    # Lowe"). Exact-key lookup missed, minted a second entry; the deterministic
    # filter caught it. Alias resolution makes it a silent no-op.
    aliased = dict(copy.deepcopy(ENTRY), aliases=["The Examiner"])
    entries = {"Hesper Lowe": aliased}
    data, ds = run('{"Hesper Lowe": {"type": "reidentify", "value": "the Examiner"}}',
                   entries, "alias value")
    check("alias-form value resolves to the canonical key",
          list(data) == ["Hesper Lowe"], str(list(data)))
    check("alias-form value generates nothing", len(ds._generated) == 0, str(len(ds._generated)))

    # --- 10: value naming an alias under a different case ------------------------
    entries = {"Hesper Lowe": dict(copy.deepcopy(ENTRY), aliases=["The Examiner"])}
    data, ds = run('{"Hesper Lowe": {"type": "reidentify", "value": "the EXAMINER"}}',
                   entries, "alias case")
    check("alias resolution is case-insensitive", list(data) == ["Hesper Lowe"], str(list(data)))

    # --- 11: two entries sharing an alias form: only the owner resolves ----------
    a = copy.deepcopy(ENTRY)
    b = copy.deepcopy(ENTRY)
    entries = {"Kira Hakari": a, "Rowan": dict(b, aliases=["the Examiner"])}
    data, ds = run('{"Rowan": {"type": "reidentify", "value": "The Examiner"}}',
                   entries, "alias owner")
    check("alias resolves to its own entry, not a neighbour",
          "Rowan" in data and "Kira Hakari" in data, str(list(data)))

    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())