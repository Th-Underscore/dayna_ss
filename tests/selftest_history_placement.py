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

# --- unified message label (§N) ----------------------------------------------
# Both producers (rolling summaries, anti-repetition own-replies) rendered
# "[message N]" / "- [message N]" while the third consumer of the message index
# used a different shape entirely. One label for every message reference keeps the
# numbering legible and stops the three formats from drifting apart again.
print("\nunified message label")


def _render_summaries(cfg: dict, rows):
    import importlib
    import sys as _sys
    import types as _t
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent
    n = "_lbl_root"
    for name, p in ((n, root), (f"{n}.agents", root / "agents"),
                    (f"{n}.agents.summarizer", root / "agents" / "summarizer")):
        if name not in _sys.modules:
            m = _t.ModuleType(name); m.__path__ = [str(p)]; _sys.modules[name] = m
    ce = importlib.import_module(f"{n}.agents.summarizer.context_engine")

    class _E(ce.ContextEngineMixin):
        def __init__(self):
            self.config = cfg

    return _E()._format_rolling_summaries(rows)


out = _render_summaries({"rolling_summary_max_chars": 280},
                        [(7, "Kira and Soren brace themselves in the cold dawn."),
                         (8, "The applicants file toward the gate.")])
check("summaries render with the unified \u00a7N label", out.startswith("\u00a77 "), repr(out[:40]))
check("the old [message N] form is gone from summaries", "[message" not in out)
check("one entry per message, oldest first", len(out.split("\n")) == 2)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ib", ROOT / "agents" / "instruction_blocks.py")
_ib = _ilu.module_from_spec(_spec)
sys.modules["ib"] = _ib
_spec.loader.exec_module(_ib)
_replies = _ib._own_replies_block([(12, "I step the last stride forward.")])
check("own-replies render with the unified \u00a7N label", "\u00a712" in _replies)
check("the old [message N] form is gone from own-replies", "[message" not in _replies)
check("the label prose names the new marker", "section-numbered" in _replies)

# The sticky-roll label the harness prefix-matches on must be untouched: the
# summaries pair is the one thing _engine_internal_messages must never cut, and it
# finds that pair by this exact prefix.
_label_src = (ROOT / "agents" / "summarizer" / "context_engine.py").read_text(encoding="utf-8")
check("the harness-matched summaries label is unchanged",
      "Summaries of earlier messages ({start}-{end - 1}" in _label_src,
      "the prefix-matching consumer in long_horizon_soak would break")


print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("  failed: " + "; ".join(FAIL))
    sys.exit(1)
print("  history_placement OK")