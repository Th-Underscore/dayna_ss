"""Hermetic checks for add_new existing-key validation.

A proposal that names an entry which already exists is a validation error the
model can fix: the query is re-issued once with feedback naming the colliding
keys (answer a reidentify record for that entity instead of re-minting), and the
deterministic filter stays as the backstop.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.discovery import Discovery  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.parsing import (  # noqa: E402
    _classify_new_entry_names,
    _filter_new_entry_names,
    _new_entry_validation_feedback,
)
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

NOSCHEMA = REPO / "user_data/example/schemas/subjects_schema_noschema.json"
sp = SchemaParser(str(NOSCHEMA), include_descriptions=True)
CHAR_MAP = sp.definitions["CharacterMap"]

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def data():
    return {
        "the Examiner": {"name": "the Examiner", "aliases": ["the Gate Warden"]},
        "the silhouette": {"name": "the silhouette"},
        "Master Orrel Vance": {"name": "Master Orrel Vance"},
    }


# --- classification -------------------------------------------------------------------------
kept, rejected = _classify_new_entry_names(["the Examiner"], data())
chk("exact existing key is rejected",
    not kept and rejected == [{"name": "the Examiner", "reason": "existing_key", "matched": "the Examiner"}],
    str(rejected))

kept, rejected = _classify_new_entry_names(["the Gate Warden"], data())
chk("an existing entry's alias is rejected",
    not kept and rejected[0]["reason"] == "existing_alias" and rejected[0]["matched"] == "the Examiner",
    str(rejected))

kept, rejected = _classify_new_entry_names(["the gate warden"], data())
chk("alias match is case/article-insensitive",
    not kept and rejected[0]["reason"] == "existing_alias", str(rejected))

kept, rejected = _classify_new_entry_names(["Orrel Vance"], data())
chk("a containment near-duplicate is flagged as similar",
    not kept and rejected[0]["reason"] == "similar" and rejected[0]["matched"] == "Master Orrel Vance",
    str(rejected))

kept, rejected = _classify_new_entry_names(["the girl", "the girl"], data())
chk("a name proposed twice is rejected once",
    kept == ["the girl"] and len(rejected) == 1 and rejected[0]["reason"] == "duplicate_proposal",
    f"{kept} {rejected}")

kept, rejected = _classify_new_entry_names(["a genuinely new name"], data())
chk("a fresh name is kept with no rejection", kept == ["a genuinely new name"] and not rejected, f"{kept} {rejected}")

chk("_filter_new_entry_names keeps its list-only signature",
    _filter_new_entry_names(["the Examiner", "a genuinely new name"], data()) == ["a genuinely new name"])

fb = _new_entry_validation_feedback(rejected=[{"name": "the Examiner", "reason": "existing_key", "matched": "the Examiner"}])
chk("feedback names the colliding key", "'the Examiner' (matches the existing key 'the Examiner')" in fb, fb)
chk("feedback forbids re-minting and asks for reidentify",
    "must NEVER be minted again" in fb and '"type": "reidentify"' in fb, fb)

# --- the query retry loop -------------------------------------------------------------------
class _Summarizer:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate_using_tgwui(self, prompt, **kw):
        self.prompts.append(prompt)
        return self.responses.pop(0), None


class _Prompts:
    def _build_subject_routing_guide(self, subject):
        return "ROUTING"

    def _create_update_prompt(self, **kw):
        return "QUERY PROMPT"

    def _branch_has_relevance_presence(self, branch_name):
        return True

    def _resolve_current_message_node(self):
        return 7


class _Formatted:
    def __init__(self):
        self.data = {}


class _Updates:
    def __init__(self):
        self.entry_calls = 0

    def _generate_validated_entry(self, **kw):
        self.entry_calls += 1
        return {"name": kw.get("entry_name")}, None


class _Reidentify:
    def _reidentify_check(self, *a, **k):
        return None

    def _post_mint_identity_merge(self, *a, **k):
        return None


def run(responses):
    summarizer = _Summarizer(responses)
    turn = DataTurn(
        summarizer=summarizer, exchange=("u", "a"), custom_state={}, history_path=None,
        schema_parser=sp, all_subjects_data={}, phase_manager=None,
    )
    updates = _Updates()
    disc = Discovery(turn, _Prompts(), updates, _Reidentify(),
                     lambda d, c, k: {"new_entry_query_prompt_template": "Q",
                                      "new_entry_prompt_template": "E"}.get(k))
    merged_calls = []
    disc._execute_mint_reidentify = lambda *a, **k: (merged_calls.append(a[5:7]), True)[1]
    payload = data()
    disc._detect_and_add_new_entries_to_branch("characters.entries", payload, _Formatted(), CHAR_MAP)
    return summarizer, updates, merged_calls, payload


# A: collision then a corrected reidentify record -> exactly 2 queries, feedback in the 2nd.
s, u, merged, payload = run([
    '{"the Examiner": {"type": "add_new"}}',
    '{"the Examiner": {"type": "reidentify", "value": "the Examiner"}}',
])
chk("collision triggers one re-query", len(s.prompts) == 2, str(len(s.prompts)))
chk("the re-query carries the validation error and the colliding key",
    "VALIDATION ERROR" in s.prompts[1] and "'the Examiner' (matches the existing key 'the Examiner')" in s.prompts[1])
chk("the first query has no validation block", "VALIDATION ERROR" not in s.prompts[0])
chk("the corrected answer is processed as a reidentify",
    merged == [("the Examiner", "the Examiner")], str(merged))
chk("no entry was minted", u.entry_calls == 0, str(u.entry_calls))

# B: the retry repeats the duplicate -> filter backstop drops it, no mint, no third query.
s, u, merged, payload = run([
    '{"the Examiner": {"type": "add_new"}}',
    '{"the Examiner": {"type": "add_new"}}',
])
chk("at most one retry", len(s.prompts) == 2, str(len(s.prompts)))
chk("the duplicate is dropped by the deterministic filter", u.entry_calls == 0, str(u.entry_calls))
chk("the existing entry was not overwritten", payload["the Examiner"] == {"name": "the Examiner", "aliases": ["the Gate Warden"]})

# C: no collision -> a single query, no feedback.
s, u, merged, payload = run(['{"a genuinely new name": {"type": "add_new"}}'])
chk("no collision -> one query only", len(s.prompts) == 1, str(len(s.prompts)))
chk("no collision -> no validation block", "VALIDATION ERROR" not in s.prompts[0])
chk("the fresh name reaches minting", u.entry_calls == 1, str(u.entry_calls))

# D: an answer with no new entries ends the pass without a retry.
s, u, merged, payload = run(['{}'])
chk("empty answer -> one query, no retry", len(s.prompts) == 1, str(len(s.prompts)))

if FAILS:
    print(f"\n{len(FAILS)} FAILURES: {FAILS}")
    sys.exit(1)
print("\nall add_new validation checks passed")
