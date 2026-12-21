"""Per-turn subject state stored as RFC 6902 deltas.

Layout under <history>/<character>/<chat id>/:
    <turn hash>/delta.json    parent turn, patch, and digest of the resulting state
    <turn hash>/<name>.json   full copies, kept only on the turn in use and on checkpoints
A turn directory without delta.json (session start, pre-delta sessions) is a snapshot by itself.
"""

import hashlib
import json
import os
from os import PathLike
from pathlib import Path

import jsonc
import jsonpatch
from jsonpointer import JsonPointerException, resolve_pointer

DELTA_FILE = "delta.json"
UNTRACKED_FILES = frozenset(
    {DELTA_FILE, "subjects_schema.json", "format_templates.json", "entity_graph.json", "instructions.json"}
)
# Names the turn directories of a chat that may hold prunable full copies.
HYDRATED_FILE = ".hydrated"


class HistoryDeltaError(RuntimeError):
    pass


def _state_files(turn_dir: Path) -> list[Path]:
    return sorted(p for p in turn_dir.glob("*.json") if p.name not in UNTRACKED_FILES)


def has_state(turn_dir: PathLike) -> bool:
    """True when the turn dir holds a delta record or any subject file."""
    d = Path(turn_dir)
    return read_record(d) is not None or bool(_state_files(d))


def _read_state(turn_dir: Path) -> dict:
    return {p.stem: jsonc.loads(p.read_text(encoding="utf-8")) for p in _state_files(turn_dir)}


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_record(turn_dir: PathLike) -> dict | None:
    try:
        return json.loads((Path(turn_dir) / DELTA_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _has_full_copies(turn_dir: Path, record: dict) -> bool:
    return all((turn_dir / f"{name}.json").exists() for name in record["subjects"])


def _digest(state: dict) -> str:
    # Subject order is irrelevant (one file each); order inside a subject reaches prompts and is not.
    by_subject = {name: state[name] for name in sorted(state)}
    return hashlib.sha256(json.dumps(by_subject).encode("utf-8")).hexdigest()


def _token(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _key_orders(current, target, pointer: str = ""):
    """Yield (pointer, keys) for objects whose key order a patch alone does not reproduce."""
    if isinstance(target, dict) and isinstance(current, dict):
        if pointer and list(current) != list(target) and current.keys() == target.keys():
            yield pointer, list(target)
        for key, value in target.items():
            if key in current:
                yield from _key_orders(current[key], value, f"{pointer}/{_token(key)}")
    elif isinstance(target, list) and isinstance(current, list):
        for i, (a, b) in enumerate(zip(current, target)):
            yield from _key_orders(a, b, f"{pointer}/{i}")


def _apply(state: dict, record: dict) -> dict:
    """Apply a record to `state` in place; the record's patch values are consumed."""
    state = jsonpatch.apply_patch(state, record["patch"], in_place=True)
    for pointer, keys in record["order"].items():
        node = resolve_pointer(state, pointer)
        for key in keys:
            node[key] = node.pop(key)
    return state


def _diff(old: dict, new: dict) -> dict:
    digest = _digest(new)
    try:
        # Round-trips keep patch values from aliasing `new` or being mutated by the trial apply.
        patch = json.loads(jsonpatch.make_patch(old, new).to_string())
        rebuilt = jsonpatch.apply_patch(old, json.loads(json.dumps(patch)))
        order = dict(_key_orders(rebuilt, new))
        exact = _digest(_apply(rebuilt, {"patch": [], "order": order})) == digest
    except Exception:
        exact = False
    if not exact:
        # make_patch can crash or emit a wrong patch on some list edits (seen on 1.33).
        patch = [{"op": "remove", "path": f"/{_token(name)}"} for name in old if name not in new]
        patch += [
            {"op": "add", "path": f"/{_token(name)}", "value": data}
            for name, data in new.items()
            if name not in old or json.dumps(old[name]) != json.dumps(data)
        ]
        order = {}
    return {"digest": digest, "patch": patch, "order": order}


def load_state(turn_dir: PathLike) -> dict:
    """Return {subject: data} for a turn, replaying from the nearest snapshot."""
    turn_dir = current = Path(turn_dir)
    chain = []
    while (record := read_record(current)) and not (record["checkpoint"] and _has_full_copies(current, record)):
        chain.append(record)
        current = current.parent / record["parent"]

    if not chain:
        return _read_state(current)
    if not current.is_dir():
        raise HistoryDeltaError(f"{turn_dir}: ancestor {current.name} is missing")

    state = _read_state(current)
    expected = chain[0]["digest"]
    try:
        for record in reversed(chain):
            state = _apply(state, record)
    except (jsonpatch.JsonPatchException, JsonPointerException, KeyError) as e:
        raise HistoryDeltaError(f"{turn_dir}: delta does not apply: {e}") from e
    if _digest(state) != expected:
        raise HistoryDeltaError(f"{turn_dir}: replay from {current.name} does not match the recorded state")
    return state


def _mark_hydrated(turn_dir: Path) -> None:
    with open(turn_dir.parent / HYDRATED_FILE, "a", encoding="utf-8") as f:
        f.write(f"{turn_dir.name}\n")


def materialize(turn_dir: PathLike) -> None:
    """Restore full copies pruned from a turn. Existing files are left untouched."""
    turn_dir = Path(turn_dir)
    record = read_record(turn_dir)
    if not record or _has_full_copies(turn_dir, record):
        return
    state = load_state(turn_dir)
    _mark_hydrated(turn_dir)
    for name, data in state.items():
        path = turn_dir / f"{name}.json"
        if not path.exists():
            _write_json(path, data)


def commit(turn_dir: PathLike, parent_dir: PathLike, checkpoint_interval: int) -> None:
    """Record the full copies in `turn_dir` as a delta against `parent_dir`."""
    turn_dir, parent_dir = Path(turn_dir), Path(parent_dir)
    parent_record = read_record(parent_dir)
    depth = parent_record["depth"] + 1 if parent_record else 1
    state = _read_state(turn_dir)
    record = {
        "parent": parent_dir.name,
        "depth": depth,
        "checkpoint": checkpoint_interval > 0 and depth % checkpoint_interval == 0,
        "subjects": list(state),
        **_diff(load_state(parent_dir), state),
    }
    _write_json(turn_dir / DELTA_FILE, record)
    _mark_hydrated(turn_dir)


def unseal(turn_dir: PathLike) -> Path | None:
    """Make an existing turn safe to overwrite.

    Turns built on it become checkpoints, and it becomes a plain snapshot until committed
    again. Returns its former parent, or None if it had no delta.
    """
    turn_dir = Path(turn_dir)
    record = read_record(turn_dir)
    if not record and not _state_files(turn_dir):
        return None

    for delta_path in turn_dir.parent.glob(f"*/{DELTA_FILE}"):
        child_record = read_record(delta_path.parent)
        if child_record["parent"] == turn_dir.name:
            materialize(delta_path.parent)
            _write_json(delta_path, {**child_record, "checkpoint": True})

    if not record:
        return None
    materialize(turn_dir)
    (turn_dir / DELTA_FILE).unlink()
    return turn_dir.parent / record["parent"]


def prune(keep: PathLike) -> None:
    """Delete full copies from the chat's other turns, except checkpoints and snapshots."""
    keep = Path(keep)
    hydrated = keep.parent / HYDRATED_FILE
    if not hydrated.exists():
        return
    for name in set(hydrated.read_text(encoding="utf-8").split()) - {keep.name}:
        turn_dir = keep.parent / name
        record = read_record(turn_dir)
        if record and not record["checkpoint"]:
            for subject in record["subjects"]:
                (turn_dir / f"{subject}.json").unlink(missing_ok=True)
    hydrated.write_text(f"{keep.name}\n", encoding="utf-8")
