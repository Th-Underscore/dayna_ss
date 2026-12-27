"""Hermetic checks for Layer 4c: relationship referents must name a live target entry."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import (  # noqa: E402
    configure_subject_names,
    dynamic_option_fields,
    nearest_referents,
    referent_subject_keys,
    referent_targets,
)

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
configure_subject_names(sp)
CHAR = sp.definitions["Character"]
GROUP = sp.definitions["Group"]
ds = DataSummarizer.__new__(DataSummarizer)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def make_ds(live=None, minted=None, characters=None, groups=None, elements=None, scenes=None, arcs=None):
    """A DataSummarizer stub whose other subjects' data is visible to the validator."""
    stub = DataSummarizer.__new__(DataSummarizer)
    stub.all_subjects_data = {
        "knowledge": {"entries": {k: {"fact": k} for k in (live or [])}},
        "characters": {"entries": {k: {"name": k} for k in (characters or [])}},
        "groups": {"entries": {k: {"name": k} for k in (groups or [])}},
        "elements": {"entries": {k: {"name": k} for k in (elements or [])}},
        "events": {
            "offscreen": {}, "chapters": {}, "beats": {},
            "scenes": {k: {} for k in (scenes or [])},
        },
        "arcs": {k: {} for k in (arcs or [])},
    }
    stub._turn_new_entries = {"knowledge": set(minted or [])}
    return stub


def validate(stub, resp, schema=CHAR, data=None):
    return stub._validate_branch_updates(
        "characters",
        data if data is not None else {"knows": {}, "status": "at the ring"},
        json.dumps(resp),
        schema_class=schema,
    )


LIVE = ["bran_gale_lit_ember", "hakari_twins_present", "sweeper_stopped_at_door"]

# --- the trait is declared where the referent lives -----------------------------------------
from extensions.dayna_ss.agents.data_summarizer.turn import DataTurn  # noqa: E402

chk("Character declares every relationship field as dynamic-options",
    list(dynamic_option_fields(CHAR)) == ["relationships", "group_status", "knows"],
    str(list(dynamic_option_fields(CHAR))))
chk("a list-typed relationship field is not referent-checked (milestones)",
    "milestones" not in dynamic_option_fields(CHAR)
    and not CHAR.get_relationship_fields()["milestones"].get("dynamic_options"))
chk("Group declares knows and the rest too",
    set(dynamic_option_fields(GROUP)) == {"relationships", "characters", "knows"},
    str(list(dynamic_option_fields(GROUP))))
chk("Element declares all four relationship fields",
    set(dynamic_option_fields(sp.definitions["Element"])) == {"relationships", "owned_by", "held_by", "events"})
chk("StoryEvent declares participants, setpieces and learned",
    set(dynamic_option_fields(sp.definitions["StoryEvent"])) == {"participants", "setpieces", "learned"})
chk("a container class declares no dynamic-options fields",
    dynamic_option_fields(sp.definitions["Characters"]) == {})
chk("target_type resolves to the knowledge subject",
    referent_subject_keys(CHAR.get_relationship_fields()["knows"]) == ["knowledge"],
    str(referent_subject_keys(CHAR.get_relationship_fields()["knows"])))
chk("archive target types resolve to (subject, bucket) pairs",
    referent_targets(CHAR.get_relationship_fields()["milestones"]) == [
        ("events", "offscreen"), ("events", "beats"), ("events", "scenes"),
        ("events", "chapters"), ("arcs", None)],
    str(referent_targets(CHAR.get_relationship_fields()["milestones"])))
chk("a multi-subject target_type resolves to each subject",
    referent_targets(sp.definitions["Element"].get_relationship_fields()["held_by"])
    == [("characters", None), ("groups", None), ("elements", None)],
    str(referent_targets(sp.definitions["Element"].get_relationship_fields()["held_by"])))

stub = make_ds(LIVE)

# --- a live referent passes -----------------------------------------------------------------
valid, errors = validate(stub, [{"path": "knows.bran_gale_lit_ember", "value": "knows"}])
chk("a live knowledge key passes", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(stub, [{"path": "knows.bran_gale_lit_ember.importance", "value": "high"}])
chk("a field inside a live referent passes", len(valid) == 1 and not errors, f"{valid} {errors}")

# --- a fabricated referent is rejected, with the nearest keys -------------------------------
valid, errors = validate(stub, [{"path": "knows.bran_gale_lit_applicant", "value": "knows"}])
chk("a fabricated key is rejected", not valid and len(errors) == 1, f"{valid} {errors}")
chk("the error names the nearest live key",
    errors and "bran_gale_lit_ember" in errors[0], str(errors))
chk("the error carries the path and the target subject",
    errors and "knows.bran_gale_lit_applicant" in errors[0] and "knowledge" in errors[0], str(errors))

valid, errors = validate(stub, [{"path": "knows.zzz_unknown_thing", "value": "knows"}])
chk("an unrelated key is rejected without a bogus suggestion",
    not valid and len(errors) == 1 and "nearest keys" not in errors[0], str(errors))

# --- a referent minted earlier this turn is legal -------------------------------------------
fresh = make_ds(LIVE, minted=["brand_new_fact"])
valid, errors = validate(fresh, [{"path": "knows.brand_new_fact", "value": "knows"}])
chk("a key minted this turn passes", len(valid) == 1 and not errors, f"{valid} {errors}")

# --- removals may name a dangling key (cleanup) ---------------------------------------------
valid, errors = validate(stub, [{"path": "knows.ghost_fact", "value": None}])
chk("null on a dangling relationship entry is a removal, not a referent error",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

valid, errors = validate(stub, [{"op": "remove", "path": "/knows/ghost_fact"}])
chk("RFC 6902 remove on a dangling key is allowed",
    len(valid) == 1 and valid[0].get("remove") is True and not errors, f"{valid} {errors}")

# --- the trait applies to every relationship field --------------------------------------------
broader = make_ds(LIVE, characters=["Kira Hakari", "Soren Hakari"], groups=["Halcyon Forge Academy"],
                  elements=["ember-stone"], scenes=["The Ashen Gate Cord Selection"], arcs=["The Unlit Ledger"])

valid, errors = validate(broader, [{"path": "relationships.Kira Hakari", "value": {"relation": "sister"}}])
chk("a live character referent passes", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "relationships.Kira Hakary", "value": {"relation": "sister"}}])
chk("a mangled character referent is rejected with the nearest key",
    not valid and errors and "Kira Hakari" in errors[0], str(errors))

valid, errors = validate(broader, [{"path": "group_status.Halcyon Forge Academy", "value": {}}])
chk("a live group referent passes", len(valid) == 1 and not errors, f"{valid} {errors}")

milestone_data = {"milestones": [], "knows": {}, "status": "at the ring"}
valid, errors = validate(broader, [{"path": "milestones.0", "value": {"title": "The Ashen Gate Cord Selection"}}],
                         data=milestone_data)
chk("a list-typed milestone write is not referent-checked", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "milestones.The Gate That Never Was.title", "value": "x"}],
                         data=milestone_data)
chk("a name where a list index belongs is an error", not valid and errors, str(errors))

ELEMENT = sp.definitions["Element"]
valid, errors = validate(broader, [{"path": "held_by.Kira Hakari", "value": {"importance": 50}}], schema=ELEMENT,
                         data={"held_by": {}, "relationships": {}})
chk("element held_by accepts a live character", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "held_by.ember-stone", "value": {"importance": 50}}], schema=ELEMENT,
                         data={"held_by": {}, "relationships": {}})
chk("element held_by accepts a live element", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "held_by.nobody_at_all", "value": {"importance": 50}}], schema=ELEMENT,
                         data={"held_by": {}, "relationships": {}})
chk("element held_by rejects an unknown holder",
    not valid and errors and "characters/groups/elements" in errors[0], str(errors))

EVENT = sp.definitions["StoryEvent"]
valid, errors = validate(broader, [{"path": "learned.bran_gale_lit_ember", "value": {"status": "known"}}],
                         schema=EVENT, data={"learned": {}, "participants": {}, "setpieces": {}})
chk("an event learned key passes", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "participants.Kira Hakari", "value": {}}], schema=EVENT,
                         data={"learned": {}, "participants": {}, "setpieces": {}})
chk("an event participant passes", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate(broader, [{"path": "setpieces.no_such_prop", "value": {}}], schema=EVENT,
                         data={"learned": {}, "participants": {}, "setpieces": {}})
chk("an event setpiece that does not exist is rejected", not valid and errors, str(errors))

# --- no live keys at all -> fail open -------------------------------------------------------
empty = make_ds([])
valid, errors = validate(empty, [{"path": "knows.bran_gale_lit_ember", "value": "knows"}])
chk("an empty target subject fails open", len(valid) == 1 and not errors, f"{valid} {errors}")

# --- the container write stays a Layer 4b error ---------------------------------------------
valid, errors = validate(stub, [{"path": "knows", "value": {"bran_gale_lit_ember": "knows"}}])
chk("a whole-container knows write is still rejected (Layer 4b)",
    not valid and errors and "one at a time" in errors[0], str(errors))

# --- private keys are ignored ---------------------------------------------------------------
valid, errors = validate(stub, [{"path": "knows._history", "value": []}])
chk("a private _-prefixed key is not referent-checked", len(valid) == 1 and not errors, f"{valid} {errors}")

# --- punctuation-only variants canonicalize onto the one live key ----------------------------
from extensions.dayna_ss.agents.data_summarizer.parsing import resolve_live_referent  # noqa: E402

check_ds = make_ds(LIVE, characters=["Kira Hakari", "Soren Hakari"], groups=["the Examiner"],
                   elements=["The Examiner's chalk slate", "The mason's notch"],
                   scenes=["The Ashen Gate Cord Selection", "The Twins' Arrival at the Ashen Gate"])

valid, errors = validate(check_ds, [{"path": "knows.bran gale lit ember", "value": "knows"}])
chk("a case/spacing variant of one live key is accepted and canonicalized",
    len(valid) == 1 and not errors and valid[0]["keyList"][1] == "bran_gale_lit_ember", f"{valid} {errors}")
chk("the canonicalized key lands on the reported path too",
    valid and valid[0]["path"] == "knows.bran_gale_lit_ember", str(valid))

hello = validate(check_ds, [{"path": "setpieces.The Examiners chalk slate", "value": {"in_use": True}}],
                 schema=EVENT, data={"learned": {}, "participants": {}, "setpieces": {}})
valid, errors = hello
chk("an apostrophe-less element key resolves to the live element key",
    len(valid) == 1 and not errors and valid[0]["keyList"][1] == "The Examiner's chalk slate", f"{valid} {errors}")

valid, errors = validate(check_ds, [{"path": "setpieces.The masons notch.present", "value": True}],
                         schema=EVENT, data={"learned": {}, "participants": {}, "setpieces": {}})
chk("a normalized match resolves under a nested field path too",
    len(valid) == 1 and not errors and valid[0]["keyList"][1] == "The mason's notch", f"{valid} {errors}")
chk("the canonical path keeps the nested field segment",
    valid and valid[0]["path"] == "setpieces.The mason's notch.present", str(valid))

valid, errors = validate(check_ds, [{"path": "held_by.Examiner", "value": {"importance": 50}}],
                         schema=ELEMENT, data={"held_by": {}, "relationships": {}})
chk("a leading-article variant resolves to the live key",
    len(valid) == 1 and not errors and valid[0]["keyList"][1] == "the Examiner", f"{valid} {errors}")

valid, errors = validate(check_ds, [{"path": "knows.bran_gale_lit_user", "value": "knows"}])
chk("a punctuation variant of nothing is still rejected",
    not valid and errors, f"{valid} {errors}")

# --- two live keys normalizing equal is ambiguous, never guessed ------------------------------
ambig = make_ds(LIVE, characters=["Kira Hakari", "Kira_Hakari"])
valid, errors = validate(ambig, [{"path": "relationships.kira hakari", "value": {"relation": "sister"}}])
chk("a variant matching two live keys is rejected as ambiguous",
    not valid and errors and "matches several live characters entries" in errors[0], str(errors))
chk("the ambiguity error names both candidates",
    errors and "Kira Hakari" in errors[0] and "Kira_Hakari" in errors[0], str(errors))

resolved, hits = resolve_live_referent("The Examiners chalk slate", {"The Examiner's chalk slate", "other"})
chk("resolve_live_referent returns the single normalized match",
    resolved == "The Examiner's chalk slate" and len(hits) == 1, f"{resolved} {hits}")
resolved, hits = resolve_live_referent("x", {"X", "x!"})
chk("resolve_live_referent returns no canonical key when ambiguous", resolved is None and len(hits) == 2, f"{resolved} {hits}")

# --- a key that exists, but in another subject, is explained by its type ---------------------
wrong_ds = make_ds(LIVE, characters=["Kira Hakari"], groups=["The applicants at the Ashen Gate"])
valid, errors = validate(wrong_ds, [{"path": "relationships.The applicants at the Ashen Gate", "value": {}}])
chk("a key from another subject is rejected", not valid and errors, f"{valid} {errors}")
chk("the error names the owning entity type",
    errors and "is a group entry, not a characters entry" in errors[0], str(errors))
chk("the wrong-subject error does not offer nearest-keys noise",
    errors and "nearest keys" not in errors[0], str(errors))

valid, errors = validate(wrong_ds, [{"path": "participants.The applicants at the Ashen Gate", "value": {}}],
                         schema=EVENT, data={"learned": {}, "participants": {}, "setpieces": {}})
chk("an event participant that is a group key names the group",
    not valid and errors and "group entry" in errors[0], str(errors))

# --- a live referent written exactly is untouched --------------------------------------------
valid, errors = validate(check_ds, [{"path": "knows.bran_gale_lit_ember", "value": "knows"}])
chk("an exact live key is not rewritten",
    len(valid) == 1 and not errors and valid[0]["keyList"][1] == "bran_gale_lit_ember"
    and valid[0]["path"] == "knows.bran_gale_lit_ember", f"{valid} {errors}")

# --- the candidate ranking ------------------------------------------------------------------
ranked = nearest_referents("hakari_twins_share_perception",
                            ["hakari_twins_present", "twins_keep_shared_perception_secret", "bran_gale_lit_ember"])
chk("ranking prefers the token-sharing key", ranked and ranked[0] == "hakari_twins_present", str(ranked))
chk("ranking caps at three candidates",
    len(nearest_referents("a_b_c_d", ["a_1", "b_2", "c_3", "d_4", "a_b"])) <= 3)



# --- supply side (11.6.6): the legal key list and the example placeholder --------------------
from extensions.dayna_ss.agents.data_summarizer.prompts import Prompts  # noqa: E402
from extensions.dayna_ss.utils.formatting import format_str_or_jinja  # noqa: E402


def make_prompts(live=None, minted=None):
    turn = DataTurn(
        summarizer=None, exchange=("", ""), custom_state={}, history_path=None,
        schema_parser=sp, phase_manager=None,
        all_subjects_data={"knowledge": {"entries": {k: {"fact": k} for k in (live or [])}}},
        turn_new_entries={"knowledge": set(minted or [])},
    )
    return Prompts(turn, None, None)


prompts = make_prompts(LIVE, minted=["fresh_fact"])
block = prompts._dynamic_options_block(CHAR)
chk("the block lists the live keys plus this turn's mints",
    all(k in block for k in LIVE + ["fresh_fact"]), block)
chk("the block names the field and the contract",
    "knows:" in block and "REFERENT KEYS" in block, block)
chk("no block when the target subject is empty", prompts._dynamic_options_block(CHAR) and
    make_prompts([])._dynamic_options_block(CHAR) == "")
chk("no block for a class without dynamic-options fields",
    prompts._dynamic_options_block(sp.definitions["Characters"]) == "")
event_block = prompts._dynamic_options_block(EVENT)
chk("the StoryEvent block lists the learned keys",
    "learned:" in event_block and LIVE[0] in event_block, event_block)
chk("the StoryEvent block skips a subject with no live keys (participants)",
    "participants:" not in event_block, event_block)

capped = make_prompts([f"fact_{i:03d}" for i in range(70)])._dynamic_options_block(CHAR)
chk("the list is capped and says how many were withheld",
    capped.count("fact_") == 60 and "(10 more)" in capped, capped[-40:])

tmpl = CHAR.defaults["branch_update_prompt_template"]
rendered = format_str_or_jinja(tmpl, schema_class="Character", enum_constraints=[], dynamic_options=block,
                               example_json={}, value={}, branch_name="characters.entries.X",
                               keys=["entries", "X"], new_entries="", exchange="", user_input="",
                               output="", scene_recap="", scene_events="", name1="a", name2="b",
                               cast_roster="", branch_list="", other_branch_lists="", item_name="x")
chk("the Character update template renders the referent block", "REFERENT KEYS" in rendered and "fresh_fact" in rendered)
rendered_empty = format_str_or_jinja(tmpl, schema_class="Character", enum_constraints=[], dynamic_options="",
                                     example_json={}, value={}, branch_name="characters.entries.X",
                                     keys=["entries", "X"], new_entries="", exchange="", user_input="",
                                     output="", scene_recap="", scene_events="", name1="a", name2="b",
                                     cast_roster="", branch_list="", other_branch_lists="", item_name="x")
chk("an empty block renders nothing", "REFERENT KEYS" not in rendered_empty)

group_tmpl = GROUP.defaults["branch_update_prompt_template"]
chk("the Group update template carries the block too", "{% if dynamic_options %}" in group_tmpl)
for tpl_name in ("Element", "StoryEvents", "Scenes", "OffscreenEvents"):
    tpl = sp.definitions[tpl_name].defaults["branch_update_prompt_template"]
    chk(f"the {tpl_name} update template carries the block", "{% if dynamic_options %}" in tpl)
    rendered = format_str_or_jinja(tpl, schema_class=tpl_name, enum_constraints=[], dynamic_options=event_block,
                                   example_json={}, value={}, branch_name="x", keys=["entries", "X"],
                                   new_entries="", exchange="", user_input="", output="", scene_recap="",
                                   scene_events="", name1="a", name2="b", cast_roster="", branch_list="",
                                   other_branch_lists="", item_name="x")
    chk(f"the {tpl_name} template renders the block", "REFERENT KEYS" in rendered, tpl_name)

example = sp.generate_example_json(CHAR)
chk("the example key teaches an existing key, not an invented one",
    list(example["knows"].keys()) == ["<existing_knowledge_key>"], str(example.get("knows")))
chk("the stance value in the example is unchanged", example["knows"]["<existing_knowledge_key>"] == "suspects")
element_example = sp.generate_example_json(ELEMENT)
chk("a multi-subject target names every target in the example key",
    list(element_example["held_by"].keys()) == ["<existing_character|group|element_key>"],
    str(list(element_example.get("held_by", {}))))
event_example = sp.generate_example_json(EVENT)
chk("the event example key names the learned subject",
    list(event_example["learned"].keys()) == ["<existing_knowledge_key>"], str(event_example.get("learned")))

# The placeholder used to tell the model that a plain 'knows' fact needs no entry
# ("that's the default") while no default exists in the engine — an absent key is
# no edge, no graph score and, past the knowledge relevance filter, no rendered entry.
for _cls_name, _cls in (("Character", CHAR), ("Group", GROUP)):
    _ph = (_cls.defaults.get("knows_placeholder") or "")
    chk(f"the {_cls_name} knows placeholder does not excuse omitting a plain known fact",
        "does NOT need an entry here" not in _ph and "differs from the default" not in _ph, _ph[-120:])
    chk(f"the {_cls_name} knows placeholder asks for a stance on every learned fact",
        "EVERY knowledge item" in _ph, _ph[-120:])

print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all referent-validation checks passed'}")
sys.exit(1 if FAILS else 0)
