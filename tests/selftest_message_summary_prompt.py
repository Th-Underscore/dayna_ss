"""Hermetic checks for the message-summary prompt rules."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.formatted_data import MessageSummarizer  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


captured: list[str] = []


def fake_generate(prompt, *args, **kwargs):
    captured.append(prompt)
    return "Kira Hakari takes the ember-stone from the Ember Annex and hides it in the old cistern.", None


stub = SimpleNamespace(
    last=SimpleNamespace(custom_state="ctx"),
    _phase_manager=None,
    generate_with_sse=fake_generate,
)
ms = MessageSummarizer.__new__(MessageSummarizer)
ms.summarizer = stub
ms.custom_state = "ctx"
ms.chunker = None
ms.history_path = None
ms.current_timestamp = "t"

MESSAGE = "Kira: I'll take the stone. Soren: Wait — you can't."
ms.generate((MESSAGE, "Soren: Fine, but be careful."), (1, 2))

check(len(captured) == 2, f"one prompt per message in the exchange: {len(captured)}")
prompt = captured[0]
check("ONE line" in prompt and "single line" in prompt, "prompt asks for a single line of plain prose")
check("no headings" in prompt and "no bullets" in prompt and "no markdown" in prompt, "prompt forbids headings, bullets and markdown")
check('"Event:"' in prompt and '"Key developments:"' in prompt and '"Unresolved:"' in prompt, "prompt names the forbidden labels")
check("under 300 characters" in prompt, "prompt carries the length bound")
check("Never replace a character, group, or element with a pronoun" in prompt, "prompt forbids pronouns for entities")
check("exact name" in prompt and "alias" in prompt and "full name" in prompt, "prompt asks for exact identifiers and full names")
check("only the characters, groups, and elements the message actually involves" in prompt, "prompt limits naming to involved entities")
check(prompt.rstrip().endswith(f'Here is the message: """\n{MESSAGE}\n"""'), "static rules precede the message, message is last")
check("Do not add anything else" not in prompt, "old prompt scaffold is gone")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
