"""End-to-end hermetic turn: Summarizer.summarize_latest_state with a scripted model.

Drives the real turn pipeline (context retrieval -> subject summarization ->
message summary -> save -> delta commit -> prune) over three exchanges in a
temporary extension dir, with the LLM replaced by a rule table and the embedding
chunker disabled. Asserts the on-disk contract the rest of the engine relies on:

- the session-start dir is a plain snapshot; each turn dir is a delta on its parent
- a checkpoint turn keeps full copies; the head keeps full copies; the rest are pruned
- load_state(head) replays to exactly what the head's files hold
- a second Summarizer instance reads the same chat back to the same state
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.runtime import runtime  # noqa: E402
from dayna_ss.agents.summarizer.core import Summarizer  # noqa: E402
from dayna_ss.rag.structured_rag import context_retriever as _cr  # noqa: E402
from dayna_ss.utils import history_delta as hd  # noqa: E402

SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json"
TEMPLATES = ROOT / "user_data" / "example" / "format_templates.json"
GREETING = "A bell rings twice."

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


class _NoChunker:
    """The embedding stack is not part of the hermetic test."""

    def __init__(self, *a, **kw):
        raise RuntimeError("chunker disabled")


def script(prompt: str) -> str:
    if "populate the fields for an initial GeneralInfo object" in prompt:
        return json.dumps({
            "writing_style": "terse third person",
            "tone": "tense",
            "themes": ["loyalty"],
            "setting": "a gatehouse",
            "rules": {},
            "objectives": [],
            "main_objective": "",
            "synopsis": "",
        })
    if "Initialize the knowledge subject with an empty entries object" in prompt:
        return json.dumps({"entries": {}})
    if "NO_UPDATES_REQUIRED" in prompt:
        return "NO_UPDATES_REQUIRED"
    return "NO"


def make_engine(ext: Path) -> Summarizer:
    s = Summarizer(ROOT / "dss_config.json")
    s.config["checkpoint_interval"] = 2

    def fake_generate(prompt, state=None, phase_id="", step_id="", history_path=None,
                      stopping_strings=None, match_prefix_only=True, **kw):
        return script(prompt), ""

    s.generate_with_sse = fake_generate
    s.generate_using_tgwui = fake_generate
    return s


def run_turns(ext: Path, turns: list[tuple[str, str]]):
    s = make_engine(ext)
    history = [["<|BEGIN-VISIBLE-CHAT|>", GREETING]]
    state = {
        "unique_id": "chat1",
        "name1": "User",
        "name2": "Assistant",
        "seed": 1,
        "context": "You are a gatehouse clerk.",
        "user_bio": "a traveler",
        "history": {"internal": [list(history[0])]},
    }
    results = []
    for user_input, output in turns:
        history.append([user_input, output])
        state["history"]["internal"] = [list(e) for e in history]
        results.append(s.summarize_latest_state(output, user_input, state, [list(e) for e in history]))
    return s, results


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dss_e2e_"))
    ext = tmp / "ext"
    (ext / "user_data" / "example").mkdir(parents=True)
    shutil.copy2(SCHEMA, ext / "user_data" / "example" / "subjects_schema.json")
    shutil.copy2(TEMPLATES, ext / "user_data" / "example" / "format_templates.json")

    prev_cr, prev_char, prev_dir = _cr.MessageChunker, runtime._current_character_provider, runtime._extension_dir
    _cr.MessageChunker = _NoChunker
    runtime.configure(extension_dir=ext, current_character_provider=lambda: "tester")
    try:
        turns = [
            ("The gate opens.", "A wind comes through."),
            ("I step into the yard.", "The bell rings again."),
            ("I call out.", "Nobody answers."),
        ]
        s, results = run_turns(ext, turns)
        fresh = make_engine(ext)
        via_fresh = fresh.retrieve_history_path(
            {"unique_id": "chat1"},
            [["<|BEGIN-VISIBLE-CHAT|>", GREETING]] + [list(t) for t in turns],
        )
    finally:
        _cr.MessageChunker = prev_cr
        runtime._current_character_provider = prev_char
        runtime._extension_dir = prev_dir

    check(all(isinstance(r, str) and r for r in results), f"every turn returned a timestamp: {results}")

    chat = ext / "user_data" / "history" / "tester" / "chat1"
    dirs = sorted((d for d in chat.iterdir() if d.is_dir()), key=lambda d: (hd.read_record(d) or {}).get("depth", 0))
    check(len(dirs) == 4, f"session-start dir + 3 turn dirs (got {len(dirs)})")
    start, t1, t2, t3 = dirs

    check(hd.read_record(start) is None, "session-start dir is a plain snapshot (no delta.json)")
    check(all(hd.read_record(d) for d in (t1, t2, t3)), "each turn dir carries a delta record")
    check(hd.read_record(t1)["parent"] == start.name, "turn 1's parent is the session-start dir")
    check(hd.read_record(t2)["parent"] == t1.name and hd.read_record(t3)["parent"] == t2.name,
          "turn dirs chain by parent")
    check(hd.read_record(t2)["checkpoint"] and not hd.read_record(t3)["checkpoint"],
          "checkpoint_interval=2 makes depth 2 a checkpoint, depth 3 a delta")

    full = {d.name: (d / "characters.json").exists() for d in (start, t1, t2, t3)}
    check(full == {start.name: True, t1.name: False, t2.name: True, t3.name: True},
          f"full copies on the snapshot, the checkpoint and the head only: {full}")

    gi = json.loads((t3 / "general_info.json").read_text(encoding="utf-8"))
    check(gi.get("writing_style") == "terse third person",
          f"general_info was populated on the first turn and carried forward: {gi.get('writing_style')!r}")

    for d in (t1, t2, t3):
        replayed = hd.load_state(d)
        on_disk = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                   for p in d.glob("*.json") if p.name not in hd.UNTRACKED_FILES}
        if on_disk:
            check(hd._digest(replayed) == hd._digest(on_disk), f"{d.name} replays to its on-disk state")
        else:
            check(hd._digest(replayed) == hd._digest(hd.load_state(t3)),
                  f"pruned dir {d.name} replays to the head's state")

    check(via_fresh == t3, f"a fresh instance resolves the same head dir ({via_fresh.name} vs {t3.name})")
    check(hd._digest(hd.load_state(via_fresh)) == hd._digest(hd.load_state(t3)),
          "a fresh instance replays the same state")

    passed = sum(ok for ok, _ in checks)
    for ok, msg in checks:
        print(f"{'PASS' if ok else 'FAIL'}: {msg}")
    print(f"{passed}/{len(checks)} checks passed")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
