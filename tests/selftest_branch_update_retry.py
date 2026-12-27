"""Hermetic checks that a validation retry keeps the valid updates from earlier attempts.

`_generate_branch_updates_with_retry` used to replace `valid_updates` with every attempt's
parse, so a single rejected path (a phantom referent slug) discarded every valid path from
the previous response when the model answered the retry with a shorter list. The valid
updates are now unioned by canonical path across attempts (the later attempt wins on a
path it re-sends) and the retry feedback asks for the complete list.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.updates import Updates  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
configure_subject_names(sp)
CHAR = sp.definitions["Character"]

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


class _PM:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Prompts:
    def _create_update_prompt(self, **kwargs):
        return "prompt"

    def _context_restatement(self, *a, **k):
        return ""


class _SeqSummarizer:
    """Replays one response per call; counts calls and keeps the prompts."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.last = type("_Last", (), {"schema_parser": sp})()

    def generate_with_sse(self, *a, **k):
        self.prompts.append(k.get("prompt", ""))
        idx = min(len(self.prompts) - 1, len(self.responses) - 1)
        return self.responses[idx], False


LIVE = ["fact_a", "fact_b", "fact_c", "fact_d", "fact_e"]


def make(update_responses):
    pm = _PM()
    summ = _SeqSummarizer([json.dumps(r) for r in update_responses])
    turn = DataTurn(
        summarizer=summ,
        exchange=("u", "a"),
        custom_state={},
        history_path=None,
        schema_parser=sp,
        all_subjects_data={"knowledge": {"entries": {k: {"fact": k} for k in LIVE}}},
        phase_manager=pm,
    )
    ds = DataSummarizer.__new__(DataSummarizer)
    updates = Updates(turn, _Prompts(), lambda *a, **k: None, ds._parse_llm_field_updates)
    return updates, summ


def run(update_responses, data=None, max_retries=2):
    updates, summ = make(update_responses)
    branch_data = data if data is not None else {"knows": {}, "status": "at the ring"}
    ok = updates._generate_branch_updates_with_retry(
        branch_name="Kira Hakari",
        data=branch_data,
        formatted_data=None,
        update_template="tpl",
        schema_class=CHAR,
        keys=[],
        phase_id="p",
        pm=_PM(),
        max_retries=max_retries,
    )
    return ok, branch_data, summ


FIVE_VALID = [{"path": f"knows.{k}", "value": "knows"} for k in LIVE[:5]]

# --- a retry that drops the earlier valid paths keeps them -----------------------------------
ok, data, summ = run([
    FIVE_VALID + [{"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.fact_a", "value": "knows"}],
])
chk("all five valid knows from attempt 1 survive a shorter retry",
    ok and set(data["knows"]) == set(LIVE[:5]), str(data["knows"]))
chk("the phantom referent is still rejected", "ghost_fact" not in data["knows"], str(data["knows"]))
chk("the retry ran twice", len(summ.prompts) == 2, str(len(summ.prompts)))
chk("the retry feedback asks for the complete list",
    len(summ.prompts) > 1 and "complete list of updates" in summ.prompts[1], summ.prompts[1][-300:])

# --- a later attempt overrides only the paths it re-sends ------------------------------------
ok, data, summ = run([
    [{"path": "knows.fact_a", "value": "knows"}, {"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.fact_a", "value": "believes"}],
])
chk("a re-sent path takes the later attempt's value",
    data["knows"].get("fact_a") == "believes", str(data["knows"]))
chk("a path absent from the retry is kept from attempt 1",
    "fact_a" in data["knows"], str(data["knows"]))

ok, data, summ = run([
    [{"path": "knows.fact_a", "value": "knows"}, {"path": "knows.fact_b", "value": "knows"},
     {"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.fact_a", "value": None}],
])
chk("a removal in the retry overrides attempt 1's write on the same path",
    "fact_a" not in data["knows"], str(data["knows"]))
chk("the untouched path from attempt 1 is still applied",
    "fact_b" in data["knows"], str(data["knows"]))

# --- the union does not resurrect a path the model replaced with a removal across attempts ---
ok, data, summ = run([
    [{"path": "knows.fact_c", "value": "knows"}, {"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.fact_c", "value": None}],
])
chk("a removal in the retry wins over the attempt-1 write (no resurrection)",
    "fact_c" not in data["knows"], str(data["knows"]))

# --- disjoint valid sets across attempts are both applied -------------------------------------
ok, data, summ = run([
    [{"path": "knows.fact_a", "value": "knows"}, {"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.fact_b", "value": "knows"}],
])
chk("disjoint valid sets from both attempts are applied",
    set(data["knows"]) == {"fact_a", "fact_b"}, str(data["knows"]))

# --- a clean first attempt is one call, unchanged --------------------------------------------
ok, data, summ = run([FIVE_VALID])
chk("a clean first attempt makes one call and applies everything",
    len(summ.prompts) == 1 and set(data["knows"]) == set(LIVE[:5]), f"{len(summ.prompts)} {data['knows']}")

# --- every attempt invalid -> nothing applied, no crash --------------------------------------
ok, data, summ = run([
    [{"path": "knows.ghost_fact", "value": "knows"}],
    [{"path": "knows.other_ghost", "value": "knows"}],
    [{"path": "knows.third_ghost", "value": "knows"}],
])
chk("three invalid attempts apply nothing",
    ok and data["knows"] == {} and len(summ.prompts) == 3, f"{data['knows']} calls={len(summ.prompts)}")

if FAILS:
    print(f"\n{len(FAILS)} check(s) failed: {FAILS}")
    sys.exit(1)
print("\nall branch-update retry checks passed")
