"""Hermetic checks for history_placement via the real rendering helper.

The defect this guards: a 14-message request where Kira's story prose arrived as
role=user and Soren's as role=assistant with no speaker names, while the same frame
carried structural scaffolding ("Summaries of earlier messages", "Current scene
state:"). The model must infer speaker identity from position alone.

Drives ContextEngineMixin._recent_dialogue_blocks — the single implementation both
placements share — rather than re-mirroring the branch.
"""
import importlib
import sys
import types as _types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# context_engine.py uses `from ...runtime import runtime`, so build the package chain
# without executing the package __init__ files (they pull the whole engine).
_ROOT_NAME = "_dss_root"
for _name, _path in (
    (_ROOT_NAME, ROOT),
    (f"{_ROOT_NAME}.agents", ROOT / "agents"),
    (f"{_ROOT_NAME}.agents.summarizer", ROOT / "agents" / "summarizer"),
):
    if _name not in sys.modules:
        _m = _types.ModuleType(_name)
        _m.__path__ = [str(_path)]
        sys.modules[_name] = _m

_ce = importlib.import_module(f"{_ROOT_NAME}.agents.summarizer.context_engine")
_recent = _ce.ContextEngineMixin._recent_dialogue_blocks

PASS: list[str] = []
FAIL: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(label)
    print(f"  {'ok  ' if cond else 'FAIL'} {label}" + (f"  [{detail}]" if detail and not cond else ""))


STORY = [
    ["I plant my boot behind her shoulder.", "The seal tells me she is close."],
    ["I drop my weight lower still.", "The count comes out flat in my throat."],
]
LAST_X_MSG = "1. Kira >> I plant my boot\n2. Soren >> The seal tells me"

print("\n_recent_dialogue_blocks")

sec, pairs = _recent(STORY, 2, "", "2", as_messages=False)
check("system renders prose into sections", len(sec) == 2, f"got {len(sec)}")
check("system emits no role pairs", pairs == [], f"got {len(pairs)}")
check("section joins the exchange as prose", STORY[0][0] in sec[0] and STORY[0][1] in sec[0])

sec_m, pairs_m = _recent(STORY, 2, "", "2", as_messages=True)
check("messages keeps the legacy pairs", len(pairs_m) == 2, f"got {len(pairs_m)}")
check("messages emits no section", sec_m == [], f"got {len(sec_m)}")
check("pair content preserved", pairs_m[0][0] == STORY[0][0] and pairs_m[0][1] == STORY[0][1])

# Content parity: identical text reaches the model either way.
flat_sec = "\n\n".join(sec)
flat_pairs = "\n\n".join("\n".join(p) for p in pairs_m)
check("content identical across placements", flat_sec == flat_pairs, f"{flat_sec!r} vs {flat_pairs!r}")

# Enumerated branch: same question text in both shapes.
sec_e, pairs_e = _recent([], 0, LAST_X_MSG, "2", as_messages=False)
check("enumerated -> section", len(sec_e) == 1 and LAST_X_MSG in sec_e[0])
_, pairs_e2 = _recent([], 0, LAST_X_MSG, "2", as_messages=True)
check("enumerated -> pair", len(pairs_e2) == 1 and pairs_e2[0][1] == LAST_X_MSG)
check("enumerated question labelled", pairs_e2[0][0].startswith("What were the last 2"))

# Bound respected: last_x truncates.
sec_b, _ = _recent(STORY, 1, "", "2", as_messages=False)
check("last_x bounds the window", len(sec_b) == 1, f"got {len(sec_b)}")

# Empty / malformed inputs: never fatal, never invented.
check("empty history yields nothing", _recent([], 0, "", "2", as_messages=False) == ([], []))
check("malformed entries skipped",
      len(_recent([["only-user", ""], [], "not-a-list"], 3, "", "2", as_messages=False)[0]) == 1)
check("empty-string exchange kept (empty assistant is valid)",
      len(_recent([["hi", ""]], 1, "", "2", as_messages=False)[0]) == 1)

# The harness's summary preservation keys on its own label, not on this helper, so a
# plain question prefix is all that must hold here.
check("question prefix stable across placements",
      pairs_e2[0][0].split("?")[0] in sec_e[0])

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("  failed: " + "; ".join(FAIL))
    sys.exit(1)
print("  history_placement OK")