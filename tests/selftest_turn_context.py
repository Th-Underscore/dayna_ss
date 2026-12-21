"""Hermetic checks for TurnContext."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.turn_context import TurnContext  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


ctx = TurnContext()
check(ctx.last is None and ctx.schema_parser is None and ctx.history_path is None,
      "empty context exposes None for last/parser/history_path")
check(ctx.config == {} and ctx.phase_manager is None, "empty context has empty config and no phase manager")

last = SimpleNamespace(schema_parser="PARSER", history_path="/tmp/hist")
ctx = TurnContext(last=last, config={"k": 1}, phase_manager="PM")
check(ctx.schema_parser == "PARSER" and ctx.history_path == "/tmp/hist",
      "schema_parser/history_path read through to last")
check(ctx.config["k"] == 1 and ctx.phase_manager == "PM", "config and phase_manager are stored as given")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
