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

sec, pairs = _recent(STORY, 2, "", "2", as_messages=False, name1="Kira Hakari", name2="Soren Hakari")
# one line per message: 2 exchanges -> 4 lines
check("system renders one labelled line per message", len(sec) == 4, f"got {len(sec)}")
check("system emits no role pairs", pairs == [], f"got {len(pairs)}")
check("the exchange's two messages both render",
      STORY[0][0] in sec[0] and STORY[0][1] in sec[1])
check("each line carries its absolute index and speaker",
      sec[0].startswith("§0§ Kira Hakari: ") and sec[1].startswith("§1§ Soren Hakari: "),
      repr(sec[0][:40]))

sec_m, pairs_m = _recent(STORY, 2, "", "2", as_messages=True)
check("messages keeps the legacy pairs", len(pairs_m) == 2, f"got {len(pairs_m)}")
check("messages emits no section", sec_m == [], f"got {len(sec_m)}")
check("pair content preserved", pairs_m[0][0] == STORY[0][0] and pairs_m[0][1] == STORY[0][1])

# Content parity: the same MESSAGE TEXT reaches the model in both placements. The
# section arm prefixes ` N name:`; the pairs arm relies on the role tag instead.
_strip = lambda t: t.split(": ", 1)[1] if ": " in t else t
_text_sec = [_strip(l) for l in sec]
_text_pairs = [t for p in pairs_m for t in p]
check("the same message text reaches both placements",
      _text_sec == _text_pairs, f"{_text_sec} vs {_text_pairs}")

# Enumerated branch: same question text in both shapes.
sec_e, pairs_e = _recent([], 0, LAST_X_MSG, "2", as_messages=False)
check("enumerated -> section", len(sec_e) == 1 and LAST_X_MSG in sec_e[0])
_, pairs_e2 = _recent([], 0, LAST_X_MSG, "2", as_messages=True)
check("enumerated -> pair", len(pairs_e2) == 1 and pairs_e2[0][1] == LAST_X_MSG)
check("enumerated question labelled", pairs_e2[0][0].startswith("What were the last 2"))

# Bound respected: last_x truncates.
sec_b, _ = _recent(STORY, 1, "", "2", as_messages=False, name1="Kira Hakari", name2="Soren Hakari")
check("last_x bounds the window", len(sec_b) == 2, f"got {len(sec_b)}")

# Empty / malformed inputs: never fatal, never invented.
check("empty history yields nothing", _recent([], 0, "", "2", as_messages=False) == ([], []))
check("malformed entries skipped",
      len(_recent([["only-user", ""], [], "not-a-list"], 3, "", "2", as_messages=False, name1="K", name2="S")[0]) == 1)
check("empty-string exchange kept (empty assistant is valid)",
      len(_recent([["hi", ""]], 1, "", "2", as_messages=False, name1="K", name2="S")[0]) == 1)

# The harness's summary preservation keys on its own label, not on this helper, so a
# plain question prefix is all that must hold here.
check("question prefix stable across placements",
      pairs_e2[0][0].split("?")[0] in sec_e[0])

# --- unified message label (§N§) ----------------------------------------------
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
check("summaries render with the unified \u00a7N\u00a7 label", out.startswith("\u00a77\u00a7 "), repr(out[:40]))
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


# --- own_replies numbering ---------------------------------------------------
print("\nown_replies numbering")

import importlib.util as _ilu2

_spec2 = _ilu2.spec_from_file_location("ib2", ROOT / "agents" / "instruction_blocks.py")
_ib2 = _ilu2.module_from_spec(_spec2)
sys.modules["ib2"] = _ib2
_spec2.loader.exec_module(_ib2)

_REAL = [
    ["POPULATE", "The world asserts itself in columns of stone."],
    ["Soren shoves forward into the dark basalt.",
     "I keep my palm flat against the cold wall while he works the latch, counting breaths between the drips."],
    ["I drop my weight lower still, boots digging.",
     "The count comes out flat in my throat because the powder has soaked into every seam of the cloth."],
]

# the real-chat assistant index for pair p is 2p+1; the population pair's reply is
# below the 80-char floor, so only pairs 1 and 2 surface.
_items = [(2 * p + 1, r[1]) for p, r in enumerate(_REAL) if len(r[1]) >= 80]
_out = _ib2._own_replies_block(_items)
check("own_replies numbers by real assistant message index",
      "\u00a73\u00a7 " in _out and "\u00a75\u00a7 " in _out, repr(_out[:120]))
check("own_replies carries the old label no more", "[message" not in _out)

# The failure mode the fix removes: numbering the ARTIFICIAL internal list instead.
# With scaffolding-only internal history (the history_placement=system default) the
# old derivation produced no replies at all.
_fake_internal = [["Summaries of earlier messages", "\u00a77 Kira and Soren brace themselves."],
                  ["Current scene state:", "Now:\n  Characters: Kira Hakari"]]
_old_style = [(2 * p + 1, r[1]) for p, r in enumerate(reversed(_fake_internal))
              if len(r[1]) >= 80]
check("the scaffolding-only internal list yields nothing to number (why the old path broke)",
      _old_style == [], f"{len(_old_style)} bogus items")


# --- internal-history sentinels must not render as prose ----------------------
print("\ninternal-history sentinels")

MARKED = [
    ["<|BEGIN-VISIBLE-CHAT|>", "I am ready to receive instructions!"],
    ["Soren shoves forward into the dark basalt.",
     "I keep my palm flat against the cold wall while he works the latch, counting breaths."],
]
_sec_m, _pair_m = _recent(MARKED, 2, "", "2", as_messages=False, name1="Kira Hakari", name2="Soren Hakari")
check("the visible-chat marker does not render as prose",
      "<|BEGIN-VISIBLE-CHAT|>" not in "\n".join(_sec_m), "sentinel leaked into the system context")
check("the greeting's synthetic reply is dropped, not quoted",
      "I am ready to receive instructions!" not in "\n".join(_sec_m))
# absolute index 2: pair 0 (the greeting) still occupies messages 0-1, so filtering it
# must not shift the numbering of the pair that follows.
check("real prose still renders after the filtered pair",
      len(_sec_m) == 2 and "latch" in _sec_m[1], f"{len(_sec_m)}: {_sec_m[:1]}")
check("a filtered greeting pair does not shift the absolute numbering",
      _sec_m[0].startswith("§2§ "), repr(_sec_m[0][:24]))
_sec_m2, _p2 = _recent(MARKED, 2, "", "2", as_messages=True)
check("the marker is filtered on the messages path too",
      all("<|BEGIN-VISIBLE-CHAT|>" not in str(x) for p in _p2 for x in p))

# own_replies is separately protected by its own length floor (the greeting reply is
# 35 chars, below the 80-char exemplar threshold), so the sentinel cannot reach it.
check("the greeting reply is below own_replies' length floor",
      len("I am ready to receive instructions!") < 80)


print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("  failed: " + "; ".join(FAIL))
    sys.exit(1)
print("  history_placement OK")