"""Hermetic checks for the Wave 2 Stage 2 Prefix-C delta computation.

Stage 2 renders, per user turn, only the part of the retrieved context that changed since
the scene's checkpoint, as a labeled block placed immediately before that turn's prompt.
The delta computation is the load-bearing new logic (architecture_notes.md 3.5 item 1),
so these checks pin its contract before the wiring exists.

Contract:
  * entries new since the checkpoint are surfaced (the recall case)
  * entries already in the checkpoint are dropped (the cost case)
  * a no-op turn produces no block at all, not an empty one
  * the block is labelled and self-describing, so a reader knows what it supersedes
  * the computation is total: missing/broken relevance data must not raise
"""
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agents"))

from example_fixtures import run_dir

FIXTURE = run_dir("shounen_adventure__9c690aae")


def ctx_with(relevance):
    """A minimal stand-in for the engine's last-retrieval-context attribute chain."""
    return SimpleNamespace(relevant_entities=relevance)


def main():
    from dayna_ss.agents.summarizer import context_engine as ce

    checks = []

    def check(name, cond, extra=""):
        checks.append((name, bool(cond), extra))

    compute = getattr(ce, "_context_delta", None)
    check("the delta computation exists on the engine", callable(compute))
    if not callable(compute):
        for name, ok, extra in checks:
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
        return 1

    baseline = {
        "characters": {"Kira": 80.0, "Soren": 75.0, "Examiner": 40.0},
        "elements": {"ring_glass": 70.0},
    }

    # 1. an entry that entered the relevance set since the checkpoint is surfaced
    new = ctx_with({
        "characters": {"Kira": 80.0, "Soren": 75.0, "Examiner": 40.0, "Gale": 65.0},
        "elements": {"ring_glass": 70.0, "whetstone": 55.0},
    })
    delta = compute(baseline, new)
    # the delta is per-subject: {subject: {new entry names}}
    check("a newly relevant entry is surfaced",
          "Gale" in delta.get("characters", set()), repr(delta))

    # 2. an entry that was already in the checkpoint is dropped
    check("an already-known entry is dropped",
          "Kira" not in delta.get("characters", set()), "Kira leaked into C")
    check("an element new to the set is also surfaced",
          "whetstone" in delta.get("elements", set()), "elements ignored")

    # 3. an unchanged turn produces nothing (C is append-only, not a re-render)
    unchanged = ctx_with(baseline)
    delta2 = compute(baseline, unchanged)
    check("no change produces an empty delta", not delta2, repr(delta2))

    # 4. an entry that LEFT the relevance set is not surfaced (C only ever adds)
    smaller = ctx_with({"characters": {"Kira": 80.0}, "elements": {}})
    delta3 = compute(baseline, smaller)
    check("an entry leaving the set is not surfaced", not delta3, repr(delta3))

    # 5. the computation must be total: no relevance data at all must not raise
    for broken in (None, {}, SimpleNamespace(relevant_entities=None)):
        try:
            out = compute(baseline, broken)
            ok = not out
        except Exception as e:
            ok = False
            out = f"raised {type(e).__name__}: {e}"
        check(f"missing relevance data is inert ({type(broken).__name__})", ok, repr(out))

    # 6. the real fixture: a genuine scene snapshot exercises the subject names that matter
    check("the fixture run supplies real state snapshots",
          FIXTURE.is_dir() and bool(list(FIXTURE.glob("turn_*"))), str(FIXTURE))

    # 7. integration: the wiring fires in a real render pass. The stub supplies a
    # relevance set that grows between the two turns, which is exactly the case C exists
    # for: a mid-scene entry the frozen head cannot see.
    from tests.selftest_scene_prefix import make_engine, FakeHistory
    engine = make_engine()
    engine.config = {"freeze_scene_prefix": True}
    ce._SCENE_PREFIX_CACHE.clear()
    ce._SCENE_DELTA_BASE.clear()

    scene = {"what": "The descent through the basalt maze.",
            "start": {"_message_node": "10_1_1",
                      "when": {"date": "N/A", "time": "Dawn", "specific_time": "Sunrise"},
                      "where": "the Ashen Gate", "who": {"characters": {}}},
            "now": {"_message_node": "12_1_1",
                    "when": {"date": "N/A", "time": "Dusk", "specific_time": "Sunset"},
                    "where": "the basalt maze", "who": {"characters": {}}}}
    subjects = {"general_info": {"premise": "Twins with dead Embers."}, "characters": {}}

    def turn(relevance):
        """One full render pass with retrieval stubbed to fixed state.

        The stub must be installed by the caller, not by another helper's stub, or the
        relevance set under test is silently replaced and the delta never sees it.
        """
        ctx = engine._ctx()
        original = type(ctx).get_retrieval_context

        def fake(self, state, history, ctx, **kw):
            rc = SimpleNamespace(current_scene=scene, subjects=subjects, messages=[],
                                 messages_metadata=[], events_full={},
                                 relevant_entities=relevance)
            eng_ret = SimpleNamespace(chunker=None)
            engine.last.custom_state = {"context": "", "history": {"internal": []}}
            engine.last.history_length = None
            # the delta reads the live relevance set through self.last.context
            engine.last.context = (engine.last.custom_state, (rc, eng_ret, 3, ""))
            return (engine.last.custom_state, (rc, eng_ret, 3, ""))

        type(ctx).get_retrieval_context = fake
        try:
            out = engine.retrieve_and_format_context({"context": "", "history": {}},
                                                     history=FakeHistory(3))
        finally:
            type(ctx).get_retrieval_context = original
        return out

    hist_a = turn({"characters": {"Kira": 80.0}})
    hist_b = turn({"characters": {"Kira": 80.0, "Gale": 65.0}})
    pairs_a = (hist_a.get("history") or {}).get("internal") or []
    pairs_b = (hist_b.get("history") or {}).get("internal") or []
    check("the first turn of a scene records the checkpoint",
          len(ce._SCENE_DELTA_BASE) == 1, str(list(ce._SCENE_DELTA_BASE)))
    check("a mid-scene entry produces a C block",
          any("NEW SINCE THIS SCENE" in str(p[0]) for p in pairs_b), "no C block rendered")
    check("the C block names the new entry",
          any("Gale" in str(p[0]) for p in pairs_b), "Gale not surfaced")
    check("the first turn produces no C block",
          not any("NEW SINCE THIS SCENE" in str(p[0]) for p in pairs_a), "block on turn 1")
    check("the frozen head is unaffected by the delta",
          "Gale" not in hist_b.get("context", ""), "delta leaked into Prefix A")

    print()
    passed = sum(1 for _, ok, _ in checks if ok)
    for name, ok, extra in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{extra}]" if extra else ""))
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())