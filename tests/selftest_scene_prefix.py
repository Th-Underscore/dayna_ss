"""Hermetic checks for the Wave 2 Stage 1 scene-stable prefix (context_engine.py).

Property under test: within one scene the rendered system context is byte-identical from
turn to turn except its SCENE FOCUS tail, and the head is rebuilt when the scene identity
changes. The real retrieve_and_format_context loop runs; no LLM is invoked, because the
loop only renders strings from snapshots.

Expected failures while writing: a stale head served across a scene boundary, and a tail
that renders empty (which would cache the whole context and freeze it entirely).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agents"))

from example_fixtures import run_dir

RUN = run_dir("shounen_adventure__b7c4cbc8")


def snap_turns(limit=31):
    out = []
    for d in sorted(RUN.glob("turn_*"), key=lambda p: int(p.name.split("_")[1])):
        n = int(d.name.split("_")[1])
        if n > limit:
            break
        if (d / "state_snapshot" / "current_scene.json").is_file():
            out.append(n)
    return out


def make_engine():
    from dayna_ss.agents.summarizer.core import Summarizer
    from dayna_ss.utils.schema_parser import SchemaParser
    eng = Summarizer.__new__(Summarizer)
    eng.config = {"message_mode": "rolling", "retrieval_placement": "system",
                  "rolling_summaries": 0, "demote_after_scenes": 6, "embed_full_schema": False,
                  "freeze_scene_prefix": True,  # tested with the mechanism on; default is off
                  "history_placement": "system"}  # default; "messages" keeps the legacy pairs
    eng.last = SimpleNamespace(
        schema_parser=SchemaParser(str(REPO / "user_data/example/schemas/subjects_schema_sceneagg.json")),
        history_path=Path("/tmp/hermetic_prefix"), history_length=None, context=None)
    return eng


class FakeHistory:
    """The minimal slice/dict surface the loop touches."""

    def __init__(self, n=0):
        # Real story prose, not placeholders: the history-placement checks assert
        # whether THIS text reaches the model as a role-tagged turn or inside the
        # system context, so the fixture must carry it.
        self.pairs = [["I plant my right boot a full stride behind her shoulder.",
                       "The seal tells me she is close now."] for _ in range(n)]

    def __getitem__(self, i):
        return self.pairs[i]

    def __len__(self):
        return len(self.pairs)

    def __bool__(self):
        return bool(self.pairs)


def stub_retrieval(engine, current_scene, subjects):
    return SimpleNamespace(
        current_scene=current_scene,
        subjects=subjects,
        messages=[], messages_metadata=[],
        events_full=subjects.get("events", {}),
    )


def run_turn(engine, scene, subjects):
    """One full render pass, with retrieval stubbed to fixed state."""
    ctx = engine._ctx()
    original = type(ctx).get_retrieval_context

    def fake(self, state, history, ctx, **kw):
        # production semantics: one custom_state per turn, memoised on self.last,
        # and history_length stays None so the re-entrancy guard does not fire.
        rc = stub_retrieval(engine, scene, subjects)
        eng_ret = SimpleNamespace(chunker=None)
        engine.last.custom_state = {"context": "", "history": {"internal": []}}
        engine.last.history_length = None
        return (engine.last.custom_state, (rc, eng_ret, 3, ""))

    type(ctx).get_retrieval_context = fake
    try:
        out = engine.retrieve_and_format_context({"context": "", "history": {}}, history=FakeHistory(3))
    finally:
        type(ctx).get_retrieval_context = original
    return out.get("context", "")


def run_turn_full(engine, scene, subjects):
    """The same render pass, but returns the whole custom_state (context + history)."""
    ctx = engine._ctx()
    original = type(ctx).get_retrieval_context

    def fake(self, state, history, ctx, **kw):
        rc = stub_retrieval(engine, scene, subjects)
        eng_ret = SimpleNamespace(chunker=None)
        engine.last.custom_state = {"context": "", "history": {"internal": []}}
        engine.last.history_length = None
        return (engine.last.custom_state, (rc, eng_ret, 3, ""))

    type(ctx).get_retrieval_context = fake
    try:
        out = engine.retrieve_and_format_context({"context": "", "history": {}}, history=FakeHistory(3))
    finally:
        type(ctx).get_retrieval_context = original
    return out


def history_pairs(out):
    return (out.get("history") or {}).get("internal") or []


def main():
    from dayna_ss.agents.summarizer import context_engine as ce
    from dayna_ss.agents.formatted_data import FormattedData

    checks = []

    def check(name, cond, extra=""):
        checks.append((name, bool(cond), extra))

    # 1. the data flag exists and marks exactly the volatile sections
    order = FormattedData.get_context_order()
    tail = [e["type"] for e in order if e.get("stability") == "turn"]
    check("the turn-stable tail is current_scene_now + the three entity_current_state blocks",
          tail == ["current_scene_now"] + ["entity_current_state"] * 3, str(tail))
    check("entity_current_state covers characters, groups and elements in that order",
          [e.get("attr") for e in order if e["type"] == "entity_current_state"]
          == ["characters", "groups", "elements"], str(order[-3:]))
    check("current_scene is scene-stable: its `start`/`what` render into the frozen head",
          next(e.get("stability") for e in order if e["type"] == "current_scene") is None)
    check("the volatile entries are last (a changed tail cannot invalidate the head)",
          [e["type"] for e in order[-4:]] == tail, str([e["type"] for e in order[-4:]]))
    check("current_scene2 is gone (its job is current_scene_now's)",
          all(e.get("type") != "current_scene2" for e in order))

    # 1a. per-entry placement override: `stability` says how often a section changes,
    # `placement` says where it renders. An inline section must never reach the head.
    inline = [e["type"] for e in order if e.get("placement") == "inline"]
    check("exactly the turn-stable entries declare placement: inline",
          inline == tail, str(inline))
    check("every inline entry is also turn-stable (volatile by nature)",
          all(e.get("stability") == "turn" for e in order if e.get("placement") == "inline"))

    # 2. the loop renders the tail into the shared prefix after the subject blocks
    scenes = snap_turns()
    check("the fixture run supplies real scene snapshots", len(scenes) >= 20, f"{len(scenes)} turns")
    scene_a_key = "10_1_1"
    scene_b_key = "20_1_1"

    # 3. the actual property, driven through the real loop
    ce._SCENE_PREFIX_CACHE.clear()
    engine = make_engine()

    scene_a = {"what": "The descent through the basalt maze.",
               "start": {"_message_node": "10_1_1",
                         "when": {"date": "N/A", "time": "Dawn", "specific_time": "Sunrise"},
                         "where": "the Ashen Gate", "who": {"characters": {}}},
               "now": {"_message_node": "12_1_1",
                       "when": {"date": "N/A", "time": "Midday", "specific_time": "High sun"},
                       "where": "the basalt maze",
                       "who": {"characters": {"Kira": {"name": "Kira", "location": "the maze"}}}}}
    subjects = {"general_info": {"premise": "Twins with dead Embers."}, "characters": {}}
    head_1 = run_turn(engine, scene_a, subjects)
    head_2 = run_turn(engine, scene_a, subjects)
    check("two turns in the same scene render identically", head_1 == head_2,
          f"{len(head_1)} vs {len(head_2)} chars")

    scene_b = dict(scene_a, start={"who": {"characters": {}}, "_message_node": "20_1_1"})
    other = run_turn(engine, scene_b, subjects)
    # The head is keyed on scene identity, so a boundary rebuilds it. Verified by the
    # cache-key check below rather than by content, because the render of `start` does
    # not include the node the key is derived from.
    keys = list(ce._SCENE_PREFIX_CACHE.keys())
    check("each scene boundary produced its own cache entry, keyed on scene identity alone",
          len(keys) == len(set(keys)) and set(keys) == {scene_a_key, scene_b_key},
          f"{len(keys)} entries: {keys}")

    # DOCUMENTED TRADEOFF, asserted so it cannot silently become a bug or be "fixed"
    # by accident: the head is frozen for the whole scene, so a state change made by
    # DSS within the scene does not reach the writer until the next scene turn. That
    # is the A-zone contract in architecture_notes.md §3.2.
    fresh = run_turn(engine, scene_a, dict(subjects, general_info={"premise": "CHANGED"}))
    check("a mid-scene state change does NOT reach the frozen head (by design)",
          fresh.split("SCENE FOCUS")[0] == head_1.split("SCENE FOCUS")[0],
          "A is scene-stable by construction")

    stale = run_turn(engine, scene_a, subjects)
    check("returning to a served scene reuses its cached head",
          stale.split("SCENE FOCUS")[0] == head_1.split("SCENE FOCUS")[0])

    # 1b. the inline section renders after Prefix B, into the history, never into A.
    out_full = run_turn_full(engine, scene_a, subjects)
    head_txt = out_full.get("context", "")
    # The split: `start`/`what` are scene-stable and belong in the frozen head; `now` is
    # turn-volatile and belongs in the inline history pair.
    check("the frozen head carries the scene-stable `start` render",
          "### Current Scene" in head_txt and "Start:" in head_txt, "start missing from head")
    check("the frozen prefix does NOT carry the volatile `now` render",
          not any("Now:" in v for v in ce._SCENE_PREFIX_CACHE.values()), "Now: leaked into the cached head")
    pairs = history_pairs(out_full)
    check("the scene state renders as a section of the system context, not a history pair",
          "Current scene state:" in head_txt and not any("Now:" in str(v) for _, v in pairs),
          f"{len(pairs)} history pairs")
    check("the scene state section lands after the verbatim conversation",
          head_txt.index("Current scene state:") > head_txt.index("RECENT CONVERSATION"),
          "scene state precedes the conversation block")

    # 4. no turn-stable section renders into a tail buffer any more (`now` moved inline),
    # so the tail is absent -- and the head must still be cached without it.
    check("no SCENE FOCUS tail is emitted (the volatile section renders inline)",
          "SCENE FOCUS" not in head_1, "a tail was rendered")

    # 5. `current_scene` renders inline, so a `now` change surfaces in the history pair and
    # never in the frozen head (the moment is carried by the pairs + inline, not by A).
    moved = dict(scene_a, now=dict(scene_a["now"],
                                   when={"date": "N/A", "time": "Dusk", "specific_time": "Sunset"}))
    after_full = run_turn_full(engine, moved, subjects)
    after = after_full.get("context", "")
    check("a `now` change does not touch the frozen prefix",
          not any("Sunset" in v for v in ce._SCENE_PREFIX_CACHE.values()), "head is not scene-stable")
    check("a `now` change is visible in the scene state section",
          "Sunset" in after.split("Current scene state:")[-1], "Sunset not surfaced")

    # 6. history_placement: the same content reaches the model in both shapes, but only
    # "system" keeps the story out of the speaker frame -- and only "system" changes the
    # freeze measurement basis (history is now a suffix inside the system message).
    ce._SCENE_PREFIX_CACHE.clear()
    hp_sys = make_engine()
    hp_sys.config["history_placement"] = "system"
    out_sys = run_turn_full(hp_sys, scene_a, subjects)
    ctx_sys = out_sys.get("context", "")
    check("history_placement=system appends a labelled RECENT CONVERSATION section",
          "RECENT CONVERSATION" in ctx_sys, "marker missing from system context")
    check("history_placement=system leaves no story prose in the message pairs",
          not [p for p in history_pairs(out_sys) if p and p[0] not in ("", "<|BEGIN-VISIBLE-CHAT|>")
               and not str(p[0]).startswith(("Summaries of earlier", "CURRENT CONTEXT", "Current scene state"))],
          "story prose leaked into the speaker frame")
    head_sys_1 = ctx_sys.split("RECENT CONVERSATION")[0]
    ce._SCENE_PREFIX_CACHE.clear()
    out_sys2 = run_turn_full(hp_sys, scene_a, subjects)
    check("the frozen head (prefix before RECENT CONVERSATION) is byte-stable in-scene",
          out_sys2.get("context", "").split("RECENT CONVERSATION")[0] == head_sys_1,
          "head churned within a scene")
    ce._SCENE_PREFIX_CACHE.clear()
    out_b = run_turn_full(hp_sys, scene_b, subjects)
    check("a scene boundary rebuilds the frozen head",
          out_b.get("context", "").split("RECENT CONVERSATION")[0] != head_sys_1,
          "head stuck across a boundary")

    ce._SCENE_PREFIX_CACHE.clear()
    hp_msg = make_engine()
    hp_msg.config["history_placement"] = "messages"
    out_msg = run_turn_full(hp_msg, scene_a, subjects)
    check("history_placement=messages keeps the legacy pairs",
          any(p and p[0] not in ("", "<|BEGIN-VISIBLE-CHAT|>") for p in history_pairs(out_msg)),
          "no pairs emitted")
    check("history_placement=messages emits no RECENT CONVERSATION section",
          "RECENT CONVERSATION" not in out_msg.get("context", ""), "section leaked")

    # VALIDATION of the commit under test: with the default placement, story prose
    # must leave the speaker frame entirely; the request then has no user/assistant
    # turn carrying fiction. Measured, not asserted by construction.
    hp = make_engine()
    hp.config["history_placement"] = "system"
    prog = "I plant my right boot a full stride behind her shoulder."
    rec = run_turn_full(hp, scene_a, subjects)
    check("VALIDATION: story prose is absent from every role-tagged pair",
          not any(prog in str(p[0]) + str(p[1]) for p in history_pairs(rec)),
          f"{len(history_pairs(rec))} pairs carry prose")
    hp2 = make_engine()
    hp2.config["history_placement"] = "messages"
    rec2 = run_turn_full(hp2, scene_a, subjects)
    check("VALIDATION: the legacy placement still delivers prose as pairs",
          any(prog in str(p[0]) + str(p[1]) for p in history_pairs(rec2)),
          "legacy path lost the prose")

    # disabled-by-default: with the flag off the loop must render every entry in place,
    # i.e. no cache lookup and no frozen head.
    ce._SCENE_PREFIX_CACHE.clear()
    off = make_engine()
    off.config["freeze_scene_prefix"] = False
    a1 = run_turn(off, scene_a, subjects)
    ce._SCENE_PREFIX_CACHE.clear()
    a2 = run_turn(off, scene_a, subjects)
    check("with freeze_scene_prefix off nothing is cached and every turn renders fresh",
          a1 == a2 and not ce._SCENE_PREFIX_CACHE)

    print(f"{'PASS ' if all(ok for _, ok, _ in checks) else 'FAIL '}")
    for name, ok, extra in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{extra}]" if extra else ""))
    bad = [n for n, ok, _ in checks if not ok]
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())