"""Hermetic checks for TurnStore: paths, subject load/save, markers."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.summarizer.core import Summarizer  # noqa: E402
from dayna_ss.utils.turn_store import TurnStore, turn_hash  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


with tempfile.TemporaryDirectory() as tmp:
    chat = Path(tmp) / "chat"
    store = TurnStore(chat)
    history = [["<|BEGIN-VISIBLE-CHAT|>", "hello"], ["a", "b"]]

    t0 = store.turn_dir(history)
    check(t0 == chat / turn_hash(history), "turn_dir is chat_dir / hash(history)")
    check(t0.name == Summarizer.hash_key(Summarizer.__new__(Summarizer), history, precision=24),
          "turn_hash matches Summarizer.hash_key")
    check(TurnStore.for_turn(t0).chat_dir == chat, "for_turn resolves the chat dir from a turn dir")

    t0.mkdir(parents=True)
    data = {"characters": {"entries": {"Kira": {"name": "Kira"}}}, "groups": {}}
    store.save_subjects(t0, data)
    check(sorted(p.name for p in t0.glob("*.json")) == ["characters.json", "groups.json"],
          "save_subjects writes one file per subject")
    loaded = store.load_subjects(t0, ["characters", "groups", "missing"])
    check(loaded["characters"] == data["characters"], "load_subjects reads the file back")
    check(loaded["missing"] == {}, "a missing subject file loads as {}")

    check(not store.is_populated(t0), "a fresh turn is not marked populated")
    store.mark_populated(t0)
    check(store.is_populated(t0), "mark_populated is visible to is_populated")
    check(TurnStore.is_populated(t0, chat / "nope"), "is_populated is true if any dir has the marker")

    # a saved file that is corrupt must raise, not load as {}
    (t0 / "groups.json").write_text("{not json", encoding="utf-8")
    try:
        store.load_subjects(t0, ["groups"])
        check(False, "corrupt subject file raises")
    except json.JSONDecodeError:
        check(True, "corrupt subject file raises")

    # editing an earlier message: the turn dir for the edited history is new and
    # empty, so it is seeded from the longest prefix that still has a saved turn.
    chat2 = Path(tmp) / "chat2"
    store2 = TurnStore(chat2)
    full = [["<|BEGIN-VISIBLE-CHAT|>", "hello"], ["u1", "a1"], ["u2", "a2"], ["u3", "a3"]]
    for i in range(1, 4):
        d = store2.turn_dir(full[:i])
        d.mkdir(parents=True)
        store2.save_subjects(d, {"characters": {"entries": {f"c{i}": {}}}})

    edited_prefix = [full[0], ["u1", "a1-edited"]]
    edited_dir = store2.turn_dir(edited_prefix)
    edited_dir.mkdir(parents=True)
    ancestor = store2.seed_from_ancestor(edited_prefix, edited_dir)
    check(ancestor == store2.turn_dir(full[:1]), "seeds from the longest existing prefix")
    check(store2.load_subjects(edited_dir, ["characters"])["characters"]
          == {"entries": {"c1": {}}}, "the seeded dir carries that prefix's state")

    check(store2.seed_from_ancestor(edited_prefix, edited_dir) is None,
          "a dir that already has state is left alone")
    orphan_dir = store2.turn_dir([["<|BEGIN-VISIBLE-CHAT|>", "unrelated"]])
    orphan_dir.mkdir(parents=True)
    check(store2.seed_from_ancestor([["<|BEGIN-VISIBLE-CHAT|>", "unrelated"]], orphan_dir) is None,
          "no saved prefix means nothing to seed")

passed = sum(ok for ok, _ in checks)
for ok, msg in checks:
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
