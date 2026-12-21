"""Hermetic checks for delta-based history.

Covers: exact replay (values and key order), full copies only on the head, root and
checkpoints, branching from a pruned turn, rewriting a turn that has children,
untracked files, and detection of a tampered base.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils import history_delta as hd  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


def write(turn: Path, state: dict):
    turn.mkdir(exist_ok=True)
    for name, data in state.items():
        (turn / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def exact(a: dict, b: dict) -> bool:
    return hd._digest(a) == hd._digest(b)


def state_at(i: int) -> dict:
    entries = {f"c{n}": {"log": list(range(n, i)), "_seen": i} for n in range(i % 4 + 1)}
    if i % 2:
        entries = dict(reversed(entries.items()))
    return {"characters": {"entries": entries}, "a~b": {"x/y~z": i, "turn": i, "flag": i % 2 == 0, "n": 1 if i % 3 else True}}


with tempfile.TemporaryDirectory() as tmp:
    chat = Path(tmp)
    turns, states = [chat / "t0"], [state_at(0)]
    write(turns[0], states[0])
    (turns[0] / "entity_graph.json").write_text("{}", encoding="utf-8")

    for i in range(1, 8):
        turns.append(chat / f"t{i}")
        states.append(state_at(i))
        hd.materialize(turns[i - 1])
        write(turns[i], states[i])
        (turns[i] / "entity_graph.json").write_text("{}", encoding="utf-8")
        hd.commit(turns[i], turns[i - 1], checkpoint_interval=3)
        hd.prune(turns[i])

    check(all(exact(hd.load_state(t), s) for t, s in zip(turns, states)), "every turn replays exactly")
    full = [i for i, t in enumerate(turns) if (t / "characters.json").exists()]
    check(full == [0, 3, 6, 7], f"full copies on root, checkpoints and head only (got {full})")
    check(all((t / "entity_graph.json").exists() for t in turns), "untracked files are never pruned")
    check("entity_graph" not in hd.load_state(turns[5]), "untracked files are not part of the state")

    branch = chat / "branch"
    hd.materialize(turns[1])
    write(branch, state_at(20))
    hd.commit(branch, turns[1], checkpoint_interval=3)
    hd.prune(branch)
    check(exact(hd.load_state(branch), state_at(20)), "branch from a pruned turn replays")
    check(not (turns[7] / "characters.json").exists(), "previous head is pruned after branching")
    check(exact(hd.load_state(turns[7]), states[7]), "previous head still replays")

    parent = hd.unseal(turns[4])
    write(turns[4], state_at(30))
    hd.commit(turns[4], parent, checkpoint_interval=3)
    hd.prune(turns[4])
    check(exact(hd.load_state(turns[4]), state_at(30)), "rewritten turn replays")
    check(exact(hd.load_state(turns[5]), states[5]), "child of a rewritten turn is unaffected")

    hd.materialize(turns[2])
    edited = {**states[2], "a~b": {"turn": "edited by hand"}}
    write(turns[2], edited)
    child = chat / "child_of_edit"
    write(child, edited)
    hd.commit(child, turns[2], checkpoint_interval=0)
    hd.prune(child)
    check(exact(hd.load_state(child), edited), "hand edits to a turn carry into its children")

    write(turns[0], state_at(40))
    try:
        hd.load_state(turns[1])
        check(False, "tampered base is detected")
    except hd.HistoryDeltaError:
        check(True, "tampered base is detected")

passed = sum(ok for ok, _ in checks)
for ok, msg in checks:
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
