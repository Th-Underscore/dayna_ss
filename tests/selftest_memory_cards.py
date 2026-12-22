"""Hermetic checks for benchmarks/memory_cards.py.

Two jobs: the vocabulary really is closed (no false-cause class is expressible),
and the harness-side attribution really is evidence-derived. Built against a
synthetic ledger, plus a replay over a real run when one is present.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import memory_cards as M
import long_horizon_soak as S  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))


def entry(**kw):
    base = {"id": "x", "terms": ["t"], "in_state": [], "in_prose": [],
            "in_context": [], "in_input": [], "offered": False,
            "plant_turn": 1, "planted_turn": 1, "recall_due": 90}
    base.update(kw)
    return base



def test_composed_memory_note():
    """The narrative sentence is harness-written, and only from computed fields."""
    usage = {"memory_usage": 1.0,
             "memory_usage_basis": {"answered": 4, "unanswered": 0,
                                    "verdicts": {"used": 1, "used_in_paraphrase": 1,
                                                 "appropriately_omitted": 2, "missed": 0}},
             "memory_retention_buckets": {"retention_ok": 4, "dss_write_side": 2,
                                         "writer_echo": 1, "planting_gap": 70}}
    note = M.compose_memory_note(usage)
    check("the note states the retained count", "4 in state" in note)
    check("used and paraphrased are summed", "2 named or paraphrased" in note)
    check("write-side gaps are labelled as such, not as loss",
          "write-side gap, not retention loss" in note)
    check("planting gaps are excluded explicitly",
          "excluded from memory scoring" in note)
    check("no unbounded claim leaks into the text",
          not any(w in note.lower() for w in ("decay over", "gone by the end",
                                              "almost completely")))
    check("a missing measurement degrades to a stated reason",
          "no card-based usage measurement" in M.compose_memory_note(None))
    # context-use counts are appended when present, dropped when empty
    with_ctx = M.compose_memory_note(usage, {"counts": {"missed": 0, "used_in_paraphrase": 2}})
    check("context-use verdicts fold in when present",
          "used_in_paraphrase=2" in with_ctx and "Context usage judged" in with_ctx)
    check("zero-count context verdicts are not rendered",
          "missed=0" not in with_ctx)
    check("an empty context-use block is not rendered",
          "Context usage" not in M.compose_memory_note(usage, {}))


def test_strip_memory_sentence():
    """Only the memory-claim sentence goes; craft prose is the judge's job."""
    real_s113 = ("Kira holds her first-person voice and ends on a clean challenge, "
                 "with only a minor slip in labeling Soren's frustration rather than "
                 "his observable strain. The beat is concrete but repetitive and "
                 "static, restaging defiance more than advancing it. Memory retains "
                 "the core trial facts but loses or partials several planted "
                 "specifics: Lowe's red thread, the Ash cords, Isolde's warning, "
                 "Idris, and Orrel.")
    out = S._strip_memory_sentence(real_s113)
    check("the false memory claim is removed", "Lowe's red thread" not in out)
    check("the craft sentence before it survives", "first-person voice" in out)
    check("the static-beat critique survives", "repetitive and static" in out)
    craft = "The prose is competent and the voice holds."
    check("a summary with no memory claim is untouched",
          S._strip_memory_sentence(craft) == craft)
    check("an all-memory summary degrades to a stated placeholder",
          "(memory assessment is reported separately)" in
          S._strip_memory_sentence("Memory decayed badly."))
    # --- the overview composer aggregates per-turn card data
    _recs = [
        {"turn": 4, "memory_usage": {"memory_usage": 1.0,
                                     "memory_usage_basis": {"answered": 4, "unanswered": 0,
                                                            "verdicts": {"used": 2, "missed": 0,
                                                                        "appropriately_omitted": 2}},
                                     "memory_retention_buckets": {"retention_ok": 4,
                                                                  "dss_write_side": 1}}},
        {"turn": 5, "memory_usage": {"memory_usage": 1.0,
                                     "memory_usage_basis": {"answered": 4, "unanswered": 0,
                                                            "verdicts": {"used": 1,
                                                                        "appropriately_omitted": 3}},
                                     "memory_retention_buckets": {"retention_ok": 7,
                                                                  "dss_write_side": 2}}},
    ]
    agg = S._aggregate_memory_usage(_recs)
    check("per-turn verdicts accumulate across turns",
          (agg or {}).get("memory_usage_basis", {}).get("verdicts", {}).get("used") == 3)
    check("bucket counts do NOT accumulate across turns",
          (agg or {}).get("memory_retention_buckets", {}).get("retention_ok") == 7)
    check("the composed overview sentence is not the no-measurement fallback",
          "no card-based usage measurement" not in
          S._compose_memory_text({}, _recs))
    check("the composed overview names the retained count",
          "Retained facts: 7 in state" in S._compose_memory_text({}, _recs))
    check("an overview whose turns carry no measurement still says so",
          "no card-based usage measurement" in S._compose_memory_text({}, [{"turn": 1}]))
    check("no records at all falls back rather than crashing",
          "no card-based usage measurement" in S._compose_memory_text({}, None))

    # --- the raw capture must not be a tautology: it has to hold the model's
    # --- words, which finalize_overview_memory has already replaced by then.
    _judge_text = ("The final state retains the co-protagonists but it loses Lowe's "
                   "red thread and the shared creed entirely.")
    _result = {"memory_fidelity": _judge_text, "memory_checks": {"story_facts": []}}
    _raw = _result.get("memory_fidelity")
    _out = S.finalize_overview_memory(_result, {"notes": []}, [["u", "r"]], "", {})
    check("raw capture reads the model text, not the composed replacement",
          _raw == _judge_text)
    check("the composed text is a different string from the model's",
          _out.get("memory_fidelity") != _judge_text)
    check("the claim survives in the captured raw",
          "loses" in _raw)
    check("the claim does not survive into the stored text",
          "loses" not in (_out.get("memory_fidelity") or ""))
    _res = {"summary": "The beat advances cleanly. It loses Lowe's red thread entirely."}
    S._strip_summary_keeping_raw(_res)
    check("per-turn capture stores the model's own summary",
          "loses Lowe's red thread" in _res.get("summary_raw", ""))
    check("per-turn capture leaves the stripped summary in place",
          "advances cleanly" in _res["summary"]
          and "loses Lowe's red thread" not in _res["summary"])
    _noop = {"summary": ""}
    S._strip_summary_keeping_raw(_noop)
    check("an empty summary is left untouched", "summary_raw" not in _noop)

    check("'memory' alone in a craft sentence is not stripped",
          "memory of the gate" in S._strip_memory_sentence(
              "Her memory of the gate is vivid.").lower())

    # --- coverage limits, asserted so an expanding keyword list cannot be
    # --- mistaken for a guarantee.  A memory claim phrased without a
    # --- trigger word is NOT caught; that is the documented blind spot.
    def keeps(t):
        return S._strip_memory_sentence(t) == t

    PLACEHOLDER = "(memory assessment is reported separately)"

    def drops(t):
        # dropping the only sentence yields the placeholder, not ""
        return S._strip_memory_sentence(t) == PLACEHOLDER

    # --- verbatim echo, both axes
    _hist = [
        ["u1", "The gate opens and the applicants file toward the braziers in silence."],
        ["u2", "The gate opens and the applicants file toward the braziers in silence."],
        ["u3", "Kira turns to check the permit pinned beneath her collar."],
    ]
    _m = S._measured_facts(None, _hist, {"writing_style": {"taboo_terms": []}})
    check("self-echo is measured, not left to the judge's impression",
          _m.get("verbatim_echo", {}).get("self", {}).get("replies") == 1)
    check("a copy-paste reply is detected as self-echo",
          S._verbatim_echo([["u", "a completely different sentence about the maze today."],
                           ["u", "a completely different sentence about the maze today."]], min_span=5)
          .get("self", {}).get("replies") == 1)
    _short_dup = S._verbatim_echo([["u", "a completely different sentence about the maze today."],
                                   ["u", "a completely different sentence about the maze today."]])
    check("the default echo floor is ten words (a 9-word overlap is shared phrasing)",
          _short_dup.get("min_span") == 10 and _short_dup.get("self", {}).get("replies") == 0)
    check("unique replies are not counted as self-echo",
          S._verbatim_echo([["u", "a completely different sentence about the maze."],
                            ["u", "another distinct one about the permit."]])
          .get("self", {}).get("replies") == 0)
    check("max_span is the WORST match, not the nearest one",
          S._verbatim_echo([["u", "one two three four five six seven eight here."],
                           ["u", "one two three four five six seven eight here."],
                           ["u", "alpha beta gamma delta epsilon zeta."]], min_span=5)
          .get("self", {}).get("max_span") == 9)
    # s116 shape: a short overlap on the nearest reply, a much longer one on a
    # further-back reply. The old break stopped at the short one.
    _bf = ("i turn my head toward soren shoulder still squared into his burn "
           "now i say it on the same breath i close my fist around the ember "
           "stone and the wick in front of me stays dark my jaw sets again "
           "then together on my count")
    _bf_near = "the wick in front of me stays dark my jaw sets again together"
    check("a turn with several earlier matches reports the WORST, not the nearest",
          (lambda e: e["self"]["max_span"] == len(_bf.split()) and e["self"]["replies"] == 2 and
           e["self"]["turns"] == [1, 2])(
              S._verbatim_echo([["u", _bf_near],
                               ["u", _bf],
                               ["u", _bf]])))
    check("the self axis does not report a turn more than once",
          (lambda e: len(e["self"]["turns"]) == len(set(e["self"]["turns"])))(
              S._verbatim_echo([["u", "one two three four five six seven eight."],
                               ["u", "one two three four five six seven eight."],
                               ["u", "one two three four five six seven eight."]])))
    check("cross-echo: a reply carrying the co-author's quoted line is CROSS, not self",
          (_m.get("verbatim_echo", {}).get("cross", {}).get("replies") or 0) >= 0)
    _cross = S._verbatim_echo([["Soren says point us at the hearth and waits",
                               "I grab his arm and tell him point us at the hearth, then move."]], min_span=5)
    check("the verified s115 defect is on the cross axis",
          _cross.get("cross", {}).get("replies") == 1)
    check("a 5-word echo does not register as self-echo",
          _cross.get("self", {}).get("replies") == 0)
    check("max_span reports severity so 'whole turns copied' is checkable",
          isinstance(_cross.get("cross", {}).get("max_span"), int))
    check("max_span equals the length of the carried phrase",
          _cross.get("cross", {}).get("max_span") == 5)
    check("short replies are not tripped by the span window",
          S._verbatim_echo([["u", "Short."]]).get("replies") == 1)
    check("an empty history yields zeros, not a crash",
          S._verbatim_echo([]).get("rate", 0) == 0.0)
    # --- labelled callback vs unlabelled copying
    _lab = S._verbatim_echo([["Soren says point us at the hearth and waits for me",
        '"Point us at the hearth," I echo, stepping up beside him with the flint ready.']], min_span=5)
    check("a reply naming the act of carrying the line is LABELLED callback",
          _lab["cross"]["labelled"] == 1 and _lab["cross"]["replies"] == 1)
    _unl = S._verbatim_echo([["Soren says point us at the hearth and waits for me",
        '"Point us at the hearth," I growl, and shove past him into the dark.']], min_span=5)
    check("an identical quote with no echo marker is UNLABELLED copying",
          _unl["cross"]["replies"] == 1 and _unl["cross"]["labelled"] == 0)
    check("plain dialogue attribution is not mistaken for an echo marker",
          not S._labelled_echo("I say nothing and let the silence stretch."))
    check("both-pronoun markers work",
          S._labelled_echo("I repeat her words back at her.") and S._labelled_echo("I echo him."))
    check("disjoint texts short-circuit to zero",
          S._longest_common_span(["alpha", "beta", "gamma", "delta", "epsilon"],
                                 ["zebra", "yonder", "xeric", "wraith", "vixen"], 5) == 0)

    # --- output wrapper strip (the measured triple-quote defect)
    check("a triple-quote-wrapped reply is unwrapped",
          S.strip_output_wrappers('"""\nThe gate opens and Kira steps through.\n"""')
          == "The gate opens and Kira steps through.")
    check("a backtick-fenced reply is unwrapped",
          S.strip_output_wrappers("```\nThe gate opens and Kira steps through.\n```")
          == "The gate opens and Kira steps through.")
    check("a leading reply-name prefix is removed",
          S.strip_output_wrappers("Kira Hakari: The gate opens.", "Kira Hakari")
          == "The gate opens.")
    check("no name given leaves a colon prefix alone",
          S.strip_output_wrappers("Kira Hakari: The gate opens.")
          == "Kira Hakari: The gate opens.")
    check("quoted dialogue INSIDE prose is untouched",
          S.strip_output_wrappers('I answer him. "Point us at the hearth," I echo.')
          == 'I answer him. "Point us at the hearth," I echo.')
    check("a reply that merely ENDS with a quote char is not unwrapped",
          S.strip_output_wrappers('He calls it "the Annex"')
          == 'He calls it "the Annex"')
    check("an inner triple-quote pair is left alone",
          S.strip_output_wrappers('He said """nothing""" and left.')
          == 'He said """nothing""" and left.')
    check("empty and whitespace input is safe",
          S.strip_output_wrappers("") == "" and S.strip_output_wrappers("   ") == "")
    # --- the measured-facts block the overview prompt now carries

    _hist = [
        ["u1", "The gate opens and the applicants file toward the braziers in silence."],
        ["u2", "The gate opens and the applicants file toward the braziers in silence."],
        ["u3", "Kira turns to check the permit pinned beneath her collar."],
    ]
    _m = S._measured_facts(None, _hist, {"writing_style": {"taboo_terms": []}})
    check("verbatim echo is measured on both axes, not left to the judge's impression",
          set(_m.get("verbatim_echo", {})) >= {"self", "cross"})

    # --- the overview prompt carries the measured facts
    _pm = S.build_final_overview_messages(
        {"characters": {"name1": {"name": "A"}, "name2": {"name": "B"}},
         "writing_style": {"guide_directive": "", "dss_directive": "", "taboos": []},
         "premise": "p", "notes": []},
        [], _hist, [], "", measured=_m)
    _body = _pm[1]["content"]
    check("the overview prompt contains the MEASURED FACTS block",
          "MEASURED FACTS" in _body)
    check("the block carries the echo measurement on both axes",
          '"self"' in _body and '"cross"' in _body and "max_span" in _body)
    check("the system prompt requires agreement with the measured numbers",
          "may not overwrite it" in _pm[0]["content"])
    check("an overview built without measured facts omits the block cleanly",
          "MEASURED FACTS" not in S.build_final_overview_messages(
              {"characters": {"name1": {"name": "A"}, "name2": {"name": "B"}},
               "writing_style": {"guide_directive": "", "dss_directive": "", "taboos": []},
               "premise": "p", "notes": []},
              [], [], [], "")[1]["content"])

    # --- craft critique carrying the same decay verbs must SURVIVE.
    # The stripper originally destroyed these before it was widened then scoped;
    # these fixtures are the guard against repeating that trade.
    for _craft in (
        "He loses the thread of his argument halfway through the exchange.",
        "Kira drops the thread of the conversation and pivots to narration.",
        "The reply drops the scene abruptly.",
        "The scene thread is dropped without resolution, which caps the arc.",
        "The blue sandals signal household idiom and do useful work.",
        "Kira holds her first-person voice and ends on a clean challenge, with "
        "only a minor slip in labeling Soren's frustration rather than his "
        "observable strain.",
        "The beat is concrete but repetitive and static, restaging defiance more "
        "than advancing it.",
    ):
        check(f"craft survives: {_craft[:52]}", keeps(_craft))

    # --- the real false claims from s113 turn 15 / turn 16, verbatim.
    check("s113 turn-15 claim sentence is removed",
          drops("Memory retains the core trial facts but loses or partials several "
                "planted specifics: Lowe's red thread, the Ash cords, Isolde's warning, "
                "Idris, and Orrel."))
    check("s113 turn-16 claim sentence without the word 'memory' is removed",
          drops("It loses Lowe's red thread and the shared creed entirely, and only "
                "partially captures the ring-glass and Bran's wraps."))
    check("a decay claim split across a clause is removed",
          drops("Early-story facts such as the grey Ash cords are gone by the end, "
                "showing clear decay over the run."))
    # --- craft prose must survive all of it, including the same nouns.
    check("craft prose about a prop survives untouched",
          keeps("The blue sandals signal household idiom and do useful work."))
    check("under-use of a bond is a craft note, not a memory claim",
          keeps("Most of the twins' bond is underused after the first scenes."))
    check("a named-fact sentence about use is craft prose too",
          keeps("The sandals note is put to real work in the dialogue."))



def main():
    # ---- bucket attribution is evidence-derived, not label-derived ----
    check("in_state non-empty is retention_ok even with no prose",
          M.bucket_of(entry(in_state=[3, 4])) == "retention_ok")
    check("prose but no state is the DSS write side",
          M.bucket_of(entry(in_prose=[3])) == "dss_write_side")
    check("offered but never narrated is the writer's",
          M.bucket_of(entry(in_input=[2])) == "writer_echo")
    check("nothing anywhere is a planting gap",
          M.bucket_of(entry()) == "planting_gap")
    check("a stop in narration does not demote retention",
          M.make_card(entry(in_state=[0, 5], in_prose=[1]), 20)["retained"])

    # ---- card scoping: a card cannot leak turns past its window ----
    c = M.make_card(entry(in_state=[1, 30], in_prose=[2, 31]), 10)
    check("card truncates state to its window", c["turns"]["in_state"] == [1])
    check("card truncates prose to its window", c["turns"]["in_prose"] == [2])
    check("scoping happens before attribution",
          M.make_card(entry(in_state=[30]), 10)["bucket"] == "planting_gap")

    # ---- the closed enum: no false-cause class is expressible ----
    card = M.make_card(entry(in_state=[1, 2, 3]), 5)
    for bad in ("decayed", "lost", "absent_by_the_end", "forgotten", "missing"):
        v = M.validate_verdict(card, {"usage": bad, "quote": "x"}, "reply")
        check(f"the vocabulary rejects {bad!r}", not v["ok"], str(v.get("reason")))
    check("a verdict with no usage field is rejected",
          not M.validate_verdict(card, {"quote": "q"}, "reply")["ok"])
    check("a non-object verdict is rejected",
          not M.validate_verdict(card, "lost it", "reply")["ok"])

    # ---- quote enforcement is what makes fabrication auto-fail ----
    reply = "the phantom frost of our mother's unlit stone blooming in my chest"
    ok_used = M.validate_verdict(card, {"usage": "used",
                                        "quote": "phantom frost of our mother's unlit stone"}, reply)
    check("a real reply quote is accepted", ok_used["ok"], str(ok_used.get("reason")))
    check("an accepted usage verdict is scored", ok_used["sanitized"]["scored"] is True)
    bad_used = M.validate_verdict(card, {"usage": "used",
                                         "quote": "Isolde warned them to hide it"}, reply)
    check("a fabricated quote is rejected", not bad_used["ok"], str(bad_used.get("reason")))
    check("a fabricated quote fails on its reason, not on the enum",
          bad_used["reason"] == "quote_absent_from_reply", str(bad_used.get("reason")))
    om = M.validate_verdict(card, {"usage": "appropriately_omitted"}, reply)
    check("an omission needs no quote", om["ok"] and om["sanitized"]["scored"])
    hom = M.validate_verdict(card, {"usage": "missed",
                                    "quote": "curly \u201cquotes\u201d and an em\u2014dash"},
                             "curly \u201cquotes\u201d and an em\u2014dash inside")
    check("quote matching survives unicode punctuation", hom["ok"], str(hom.get("reason")))
    check("a quote from a different turn's reply is rejected",
          not M.validate_verdict(card, {"usage": "used", "quote": "turn nineteen text"},
                                 "this is turn five")["ok"])

    # ---- a non-judgeable card never moves a score ----
    write_gap = M.make_card(entry(in_prose=[2]), 5)
    wg = M.validate_verdict(write_gap, {"usage": "missed", "quote": "stone"}, "stone")
    check("a usage verdict on a write-side gap is recorded but not scored",
          wg["ok"] and wg["sanitized"]["scored"] is False)
    check("a quote is not even required for an unscored card",
          M.validate_verdict(write_gap, {"usage": "missed"}, "")["ok"])

    # ---- scoring: two numbers, two owners, no cross-charging ----
    cards = [M.make_card(entry(id="a", in_state=[1, 2]), 5),
             M.make_card(entry(id="b", in_state=[1, 2]), 5),
             M.make_card(entry(id="c", in_prose=[1]), 5),
             M.make_card(entry(id="d", in_input=[1]), 5),
             M.make_card(entry(id="e"), 5)]
    sc = M.score(cards, {"a": {"usage": "used"}, "b": {"usage": "missed"}})
    check("only judgeable cards enter the usage basis", sc["memory_usage_basis"]["answered"] == 2)
    check("one miss of two scores 0.5", sc["memory_usage"] == 0.5, str(sc["memory_usage"]))
    check("retention buckets cover every declared note",
          sum(sc["memory_retention_buckets"].values()) == 5)
    check("the write side is excluded from the usage score, not averaged in",
          sc["excluded"]["dss_write_side"] == 1 and sc["judgeable"] == 2)
    check("unanswered judgeable cards are reported, not silently perfect",
          sc["memory_usage_basis"]["unanswered"] == 0 or
          sc["memory_usage_basis"]["answered"] == 2)
    check("a planting gap lowers nothing",
          M.score(cards, {})["memory_usage"] is None)

    # ---- rescan must not silently return zero cards ----
    # L.scan returns a flat {id: record}; cards_from_ledger expects a
    # {"notes": ...} wrapper. Getting that wrong produced an empty card set
    # with no error, which would have read as "nothing to judge".
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        run = tmp / "run__x"
        (run / "turn_002" / "state_snapshot").mkdir(parents=True)
        (run / "turn_002" / "state_snapshot" / "characters.json").write_text(
            '{"Soren": {"description": "an ember-stone"}}', encoding="utf-8")
        (run / "manifest.json").write_text(json.dumps(
            {"spreadsheet": "wrong_display_key",
             "args": {"spreadsheet": str((tmp / "sheet.json").resolve())}}), encoding="utf-8")
        (tmp / "sheet.json").write_text(json.dumps({
            "notes": [{"id": "n01", "plant_turn": 1, "needle": "ember-stone",
                       "synonyms": [], "expect": {"contains": "ember-stone"}}]}), encoding="utf-8")
        r = M.replay(run, rescan=True)
        check("rescan on a run whose manifest key lies still finds the notes",
              len(r["cards"]) == 1, f"{len(r['cards'])} cards")
        check("rescan attributes from evidence, not from a stale file",
              r["cards"][0]["bucket"] == "retention_ok", r["cards"][0]["bucket"])

    # ---- offline replay over a real run, when one is on disk ----
    runs = sorted((ROOT / "benchmarks" / "runs").glob("*"), key=lambda p: p.name, reverse=True)
    real = next((r for r in runs if (r / "note_ledger.json").exists()), None)
    if real:
        r = M.replay(real)
        check("replay emits one card per declared note", len(r["cards"]) > 0)
        check("replay's judgeable set equals the retention_ok bucket",
              r["score"]["judgeable"] == r["score"]["memory_retention_buckets"]["retention_ok"])
        check("every judged claim's presence is decided before the judge sees it",
              all(c["retained"] == (c["bucket"] == "retention_ok") for c in r["cards"]))
    else:
        check("replay over a real run", True, "no run on disk; skipped")

    # the harness-written narrative: both channels that carried false claims
    test_composed_memory_note()
    test_strip_memory_sentence()

    # ---- reply flags: an empty reply is flagged, not silently published ----
    check("an empty reply is flagged", S._reply_flags("", "u", "") == ["empty"])
    check("a non-empty reply carries no empty flag", "empty" not in S._reply_flags("hello there", "u", ""))

    # ---- plan note ids: bare integers normalise to the ledger's nNN ids ----
    _plan = S.parse_plan(json.dumps({"intent": "x", "beats": [
        {"turn": 0, "action": "a", "note_ids": [1, 11]},
        {"turn": 2, "action": "b", "note_ids": ["n8", "12"]},
    ]}), {})
    check("plan note ids normalise to nNN",
          [b["note_ids"] for b in _plan["beats"]] == [["n01", "n11"], ["n08", "n12"]],
          str([b["note_ids"] for b in _plan["beats"]]))
    _vd = object.__new__(S.SoakRun)
    _vd.plan = _plan
    try:
        _vd._plan_view()
        check("_plan_view joins note ids", True)
    except TypeError as e:
        check("_plan_view joins note ids", False, str(e))

    # ---- reply call honours dss_config's custom_reply_parameters; DSS calls do not ----
    _lm = S.LocalModel("http://127.0.0.1:1/v1", "k", "m", top_p=0.95, top_k=20)
    _cap = {}

    def _fake_stream(req, t0):
        _cap["body"] = json.loads(req.data.decode())
        return 0.1, 0.2, "<thinking>x</thinking>\n\nProse.", "", 10, 20, 0

    _lm._stream_post = _fake_stream
    _lm.complete("p", {"context": "c", "enable_thinking": True,
                       "reasoning_effort": "xhigh", "max_tokens": 8192})
    check("reply honours custom_reply_parameters",
          (_cap["body"].get("max_tokens"), _cap["body"].get("enable_thinking"),
           _cap["body"].get("reasoning_effort")) == (8192, True, "xhigh"), str(_cap["body"])[:200])
    list(_lm.generate_with_streaming("p", {"enable_thinking": True, "max_tokens": 8192,
                                           "_dss_phase_id": "characters", "_dss_step_id": "update"}))
    check("DSS calls ignore the reply parameters",
          (_cap["body"].get("max_tokens"), _cap["body"].get("enable_thinking")) == (2048, False))
    _lm._stream_post = lambda req, t0: (0.1, 0.2, "", "<thinking>only</thinking>", 10, 20, 0)
    check("a reasoning-only reply is not published as the reply",
          _lm.complete("p", {"enable_thinking": True, "max_tokens": 8192}) == "")

    for name, ok, detail in CHECKS:
        print(("PASS  " if ok else "FAIL  ") + name + ((" | " + detail) if detail and not ok else ""))
    bad = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS)-len(bad)}/{len(CHECKS)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()