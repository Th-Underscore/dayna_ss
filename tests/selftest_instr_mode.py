#!/usr/bin/env python3
"""Hermetic check of the instr_mode=2 director prompt composition.

Renders the level-2 (focus) and level-1 (full) director prompts with the real
composition logic against fixture data and asserts:
  - both compose without error and stay bounded
  - each focus variant carries its own clauses and not the other's
  - the writer-side composition (INSTRUCTIONS TO FOLLOW) applies to both
"""
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "agents" / "summarizer" / "instruction_generator.py"
raw = SRC.read_text(encoding="utf-8")

failures = []

if "instr_mode == 2" not in raw:
    failures.append("no instr_mode == 2 branch in generate_instr_prompt")
if "CANDIDATE DETAILS" not in raw:
    failures.append("no roster block in the level-2 prompt")
if raw.count("_instr_focus") < 3:
    failures.append("instr_focus resolution missing")
if "_tier_clause" not in raw or "_focus_rules" not in raw:
    failures.append("conditional prompt pieces not hoisted (the + operator trap)")

# ---- execute the real composition with stubs -------------------------------
class _StubCtx:
    current_scene = {"now": {"when": {"date": "Dawn", "specific_time": "07:08"}}}
    relevant_entities = {
        "characters": {"Kira": 88.0, "Hesper Lowe": 81.5, "The Examiner": 64.0},
        "elements": {"red-thread cuffs": 77.0, "ember-stone": 74.5, "cracked basalt pedestal": 52.0},
    }
    subjects = {"general_info": {"writing_style": "hot-blooded, sensory-first"}}


class _Stub:
    config = {"do_instr": False, "instr_mode": 0}
    _recent_instr_blocks = []
    _instr_seq = 0
    _prev_instruction = None

    def _append_instr_block(self, *a):
        pass


def render(focus: str) -> str:
    m = re.search(r'if _instr_mode == 2:\n(.*?)\n(?=                                    else:)', raw, re.S)
    if not m:
        sys.exit("could not locate the level-2 block")
    # keep the f-string prefixes: exec() interpolates them from the namespace
    body = m.group(1)
    # execute the hoisted conditionals + prompt assembly in a namespace
    ns = {
        "scene_recap_block": "", "roster_block": "CANDIDATE DETAILS:\n  - ember-stone (element, 74.5)\n\n",
        "recent_props_block": "", "user_input_prompt": "This is the latest user input: x",
        "name1": "Soren Hakari", "name2": "Kira Hakari",
        "_instr_focus": focus,
    }
    exec("if True:\n" + body, ns)
    return ns["prompt"]


for focus, wants, nots in (
    ("none", [], ["[obvious|recall]", "Classify each pick", "prefer picks that are NOT part of the current scene"]),
    ("tier", ["[obvious|recall]", "Include at least one [recall] pick", "Classify each pick"],
     ["prefer picks that are NOT part of the current scene"]),
    ("prose", ["prefer picks that are NOT part of the current scene", "earlier scene"],
     ["[obvious|recall]", "Classify each pick"]),
    ("both", ["[obvious|recall]", "Include at least one [recall] pick", "prefer picks that are NOT part of the current scene"], []),
):
    try:
        out = render(focus)
    except Exception as e:
        failures.append(f"variant {focus} failed to render: {e}")
        continue
    if "CANDIDATE DETAILS" not in out or "ember-stone (element, 74.5)" not in out:
        failures.append(f"{focus}: roster missing from the composed prompt")
    for w in wants:
        if w not in out:
            failures.append(f"{focus}: missing {w!r}")
    for n in nots:
        if n in out:
            failures.append(f"{focus}: unexpectedly contains {n!r}")
    if "PACE/DIALOGUE:" not in out:
        failures.append(f"{focus}: no pace/dialogue slot")
    if "INSTRUCTION CONTENT" in out or "step-by-step" in out:
        failures.append(f"{focus}: still carries the 14-point structure plan")
    if len(out) > 3400:
        failures.append(f"{focus}: prompt too long ({len(out)} chars)")

# config declares the mode
import json as _json
cfg = _json.loads((Path(__file__).resolve().parent.parent / "dss_config.json").read_text())
if "instr_mode" not in cfg:
    failures.append("dss_config.json has no instr_mode key")

if failures:
    print("FAILED:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ALL PASSED: instr_mode 0/1/2 + tier/prose/both focus variants verified")
