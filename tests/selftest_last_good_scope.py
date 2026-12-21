"""Hermetic checks for the chat-scoped last-known-good subject fallback.

The Summarizer instance outlives a chat (module-level singleton in script.py and
ui_chat.py), so the remembered non-empty subject state must be keyed by chat
directory: an empty subject in chat B must not be "restored" from chat A, while
chat A's own remembered state still restores.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.summarizer.core import Summarizer  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json"
checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


def engine():
    eng = Summarizer.__new__(Summarizer)
    eng._last_good_subjects = {}
    eng.last = SimpleNamespace(schema_parser=SchemaParser(str(SCHEMA)))
    return eng


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    chat_a = root / "chat_a" / "turn0"
    chat_b = root / "chat_b" / "turn0"
    for d in (chat_a, chat_b):
        d.mkdir(parents=True)

    eng = engine()
    good = {"entries": {"Kira": {"name": "Kira", "importance": {"score": 80}}}}
    eng.remember_good_subject(chat_a, "characters", good)

    data_b, _ = eng._load_all_subjects_data(chat_b)
    check(data_b.get("characters") == {}, "chat B does not restore chat A's characters")

    data_a, _ = eng._load_all_subjects_data(chat_a)
    check(data_a.get("characters", {}).get("entries", {}).get("Kira") is not None,
          "chat A restores its own remembered characters")

    # A chat B subject file that exists is used as-is, never replaced by chat A's state.
    (chat_b / "characters.json").write_text(json.dumps({"entries": {"Voss": {}}}), encoding="utf-8")
    data_b2, _ = eng._load_all_subjects_data(chat_b)
    check(list(data_b2.get("characters", {}).get("entries", {})) == ["Voss"],
          "chat B's own file wins over any remembered state")

    # Remembered state is a copy: mutating the caller's dict after remembering has no effect.
    src = {"entries": {"A": {}}}
    eng.remember_good_subject(chat_a, "elements", src)
    src["entries"]["A"]["mutated"] = True
    restored, _ = eng._load_all_subjects_data(chat_a)
    check("mutated" not in restored.get("elements", {}).get("entries", {}).get("A", {}),
          "remembered state is deep-copied")

    # Empty data is never remembered.
    eng.remember_good_subject(chat_a, "groups", {})
    check("groups" not in eng._last_good_subjects[str(chat_a.parent)],
          "empty subject data is not remembered")

passed = sum(ok for ok, _ in checks)
for ok, msg in checks:
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
