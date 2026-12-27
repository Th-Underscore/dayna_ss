"""Hermetic checks for the post-mint content gate.

Drives the real `_post_mint_identity_merge` against the real s122 turn_031 roster
(where the Old Ash / Orrel duplicate pair actually exists) with a scripted
generate_using_tgwui, so the gate's firing condition, its arbitration direction
and its merge are exercised rather than mirrored.

Run: python3 tests/selftest_post_mint_gate.py
"""
import importlib
import json
import sys
import types as _types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_ROOT_NAME = "_dss_test_root"
for _name, _path in (
    (_ROOT_NAME, ROOT),
    (f"{_ROOT_NAME}.agents", ROOT / "agents"),
    (f"{_ROOT_NAME}.agents.data_summarizer", ROOT / "agents" / "data_summarizer"),
):
    if _name not in sys.modules:
        _m = _types.ModuleType(_name)
        _m.__path__ = [str(_path)]
        sys.modules[_name] = _m

reidentify = importlib.import_module(f"{_ROOT_NAME}.agents.data_summarizer.reidentify")
parsing = importlib.import_module(f"{_ROOT_NAME}.agents.data_summarizer.parsing")
DataTurn = importlib.import_module(f"{_ROOT_NAME}.agents.data_summarizer.turn").DataTurn

from example_fixtures import run_dir

FIXTURE = run_dir("shounen_adventure__56b797bb") / "turn_031/state_snapshot/characters.json"
CHECKS = []


def check(label, ok, detail=""):
    CHECKS.append((label, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}: {label}" + (f" -- {detail}" if detail else ""))


class ScriptedGate:
    """Stands in for the DataSummarizer mixin: config + scripted gate verdicts."""

    def __init__(self, verdicts, config=None):
        self.verdicts = list(verdicts)
        self.calls = []
        self.custom_state = {}
        self.history_path = ""
        self._new_entry_names = {}
        self.config = config or {"reidentify_description_scan": True}

    @property
    def summarizer(self):
        # the mixin reads self.summarizer.config; this stub is its own summarizer
        return self

    def generate_using_tgwui(self, prompt=None, stopping_strings=None, **kwargs):
        self.calls.append(prompt)
        return (self.verdicts.pop(0) if self.verdicts else ""), "stop"

    def _create_update_prompt(self, **kwargs):
        entry_name = kwargs.get("entry_name", "")
        candidate = kwargs.get("candidate", "")
        return f"gate: is {entry_name} the same being as {candidate}?"

    def _get_effective_setting(self, data, schema_class, name):
        if name == "reidentify_query_prompt_template":
            return "Is {{ entry_name }} the same being as {{ candidate }}? {{ candidate_data }}"
        return None


class Formatted:
    def __init__(self):
        self.data = {}


def make_gate(verdicts, config=None):
    gate = ScriptedGate(verdicts, config)
    turn = DataTurn(
        summarizer=gate,
        exchange=("", ""),
        custom_state=gate.custom_state,
        history_path=gate.history_path,
        schema_parser=None,
        all_subjects_data={},
        phase_manager=None,
        new_entry_names=gate._new_entry_names,
    )
    # the collaborator records its LLM calls and verdicts through the scripted gate
    return reidentify.Reidentify(turn, prompts=gate, get_effective_setting=gate._get_effective_setting)


roster = json.loads(FIXTURE.read_text())["entries"]
check("fixture carries the real duplicate pair", {"Old Ash", "Orrel"} <= set(roster), str(list(roster)))


def run_case(label, branch_data, entry_name, verdicts, config=None):
    gate = make_gate(verdicts, config)
    fd = Formatted()
    fd.data = {"Characters": branch_data}
    keys = ["Characters"]
    result = gate._post_mint_identity_merge(
        "Characters", branch_data, None, fd, keys, entry_name, branch_data.get(entry_name, {})
    )
    return gate, fd, result


# --- 1. the scan proposes the true duplicate, above floor -------------------
data = json.loads(json.dumps(roster))
# scored on a pristine copy: the case below mutates the roster it is given
top = parsing._description_candidates(
    json.loads(json.dumps(roster)), "Orrel", ["description", "biography"]
)
check("true duplicate ranks first post-mint", top and top[0][0] == "Old Ash", f"top={top[:2]}")
check("top score clears the floor", top and top[0][1] >= reidentify.POST_MINT_SCAN_FLOOR, f"top={top[:1]}")
gate, fd, survivor = run_case("duplicate", data, "Orrel", ["Old Ash"])
check("gate fires exactly one call", len(gate.turn.summarizer.calls) == 1, f"{len(gate.turn.summarizer.calls)} calls")
check("SAME merges into the existing entry", survivor == "Old Ash", f"survivor={survivor}")
check("duplicate entry dropped from data", "Orrel" not in data, f"keys={list(data)}")
check("duplicate dropped from the formatted view", "Orrel" not in fd.data["Characters"])
check("new-entry registry cleaned", "Orrel" not in gate.turn.new_entry_names.get("Characters", set()))
aliases = data.get("Old Ash", {}).get("aliases")
check("proposed name folded into aliases", isinstance(aliases, list) and "Orrel" in aliases, f"aliases={aliases}")
check("existing entry survives", "Old Ash" in data and data["Old Ash"].get("description", "").startswith("An elderly man"))

# --- 2. negative verdict keeps the mint ------------------------------------
data2 = json.loads(json.dumps(roster))
gate2, _, survivor2 = run_case("different", data2, "Old Ash", ["NO"])
check("NO keeps the mint", survivor2 is None, f"survivor={survivor2}")
check("NO leaves both entries", {"Old Ash", "Orrel"} <= set(data2), f"keys={list(data2)}")

# --- 3. garbage response fails open ----------------------------------------
data3 = json.loads(json.dumps(roster))
rambling = ("Well, it is honestly quite hard to say for certain because on the one hand the coat and the "
            "cuff line up but on the other hand the timeline of when each of them was last actually seen "
            "at the gate remains genuinely ambiguous to me.")
gate3, _, survivor3 = run_case("garbage", data3, "Orrel", [rambling])
check("prose response fails open", survivor3 is None)
check("fail-open keeps the mint", "Orrel" in data3)

# --- 4. sibling pair: veto keeps it off the candidate list -----------------
twins = {
    "Kira Hakari": {"description": "Kira shares one perception with her twin brother Soren Hakari.", "biography": ""},
    "Soren Hakari": {"description": "Soren shares one perception with his twin sister Kira Hakari.", "biography": ""},
}
twin_cands = reidentify._description_candidates(twins, "Kira Hakari", ["description", "biography"])
check("reciprocal-name veto drops the sibling pair", not twin_cands, f"cands={twin_cands}")

# --- 5. below-floor proposals do not cost a call ---------------------------
weak = {
    "ent a": {"description": "stands near the gate", "biography": ""},
    "ent b": {"description": "waits by the door", "biography": ""},
}
gate5, _, survivor5 = run_case("weak", weak, "ent a", ["ent b"])
check("no call when the top score is below floor", len(gate5.turn.summarizer.calls) == 0, f"{len(gate5.turn.summarizer.calls)} calls")
check("weak proposal mints", survivor5 is None and "ent a" in weak)

# --- 6. flag off is a complete no-op ---------------------------------------
data6 = json.loads(json.dumps(roster))
gate6, _, survivor6 = run_case("flag-off", data6, "Orrel", ["Old Ash"],
                               config={"reidentify_description_scan": False})
check("flag off makes zero calls", len(gate6.turn.summarizer.calls) == 0)
check("flag off keeps the mint", survivor6 is None and "Orrel" in data6)

failed = [c for c in CHECKS if not c[1]]
print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
sys.exit(1 if failed else 0)