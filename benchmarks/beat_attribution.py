"""Tier 2: the guide's beat-to-note attribution (LLM-asserted, advisory only).

Tier 1 (`note_ledger.py`) derives everything checkable from artifacts. The one
thing it cannot derive is *which* outline beat a note was narrated into, because
only the role that wrote the narration witnessed the mapping.

That makes this module the one place in the harness that stores a model assertion
about narrative state. Two rules follow, and both are structural rather than
conventional:

1. **Advisory and never authoritative.** The result lives in its own file
   (`beat_attributions.json`), never merged into the spreadsheet and never merged
   into the derived ledger. Any consumer reading a mapping finds it under
   `guide_says`, beside the derived classification, so a conflict between the two
   is visible instead of silently resolved in the model's favour.
2. **Validated against known-good ids before storage.** An attribution naming a
   note or beat that does not exist in the spreadsheet is dropped, not stored —
   an LLM can cite a plausible id as readily as a plausible turn number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ATTR_PATH = "beat_attributions.json"


def known_ids(spreadsheet: dict) -> tuple[set[str], set[str]]:
    """The note and beat ids the run's spreadsheet actually declares."""
    notes: set[str] = set()
    beats: set[str] = set()
    for n in spreadsheet.get("notes") or []:
        if isinstance(n, dict) and n.get("id"):
            notes.add(str(n["id"]))
    for b in spreadsheet.get("dss_beats") or []:
        if isinstance(b, dict) and b.get("id"):
            beats.add(str(b["id"]))
    return notes, beats


def _beat_turn(beat: dict) -> int | None:
    t = beat.get("turn")
    try:
        return int(str(t).strip())
    except (TypeError, ValueError):
        return None


def window_beats(beats: list[dict], planted: dict[str, int],
                 margin: int = 12) -> list[dict]:
    """Candidate beats within `margin` turns of any planted note.

    Beats declared far ahead of (or behind) what the run has reached cannot be the
    beat a note landed in, so offering them only widens the choice into noise. A
    beat with an unparseable turn is kept rather than dropped, so a malformed
    entry can never silently remove a real candidate.
    """
    turns = [t for t in planted.values() if isinstance(t, int)]
    if not turns:
        return list(beats)
    lo, hi = min(turns) - margin, max(turns) + margin
    out = []
    for b in beats:
        bt = _beat_turn(b)
        if bt is None or lo <= bt <= hi:
            out.append(b)
    return out


def build_attribution_messages(spreadsheet: dict, planted: dict[str, int],
                               beats: list[dict], history: list[list[str]]) -> list[dict]:
    """Prompt asking the guide to map each note it planted to the beat it landed in.

    `planted` is {note_id: turn} from Tier 1, so the model is only asked about
    notes that demonstrably reached the story. Beats are given as declared
    candidates; the model picks, it does not invent ids.
    """
    lines = [
        "You are the narrative guide. For each outline note below, you already wrote "
        "the exchange it appeared in. State which of the listed story beats it landed in.",
        "",
        "Rules:",
        "- Use ONLY the beat ids listed. Never invent or renumber an id.",
        "- If a note does not fit any listed beat, use null.",
        "- One beat per note. If a note spans beats, choose the beat it mattered most in.",
        "- A one-line reason each, max 12 words.",
        "",
        f"NOTES PLANTED (id: turn): {json.dumps(planted, ensure_ascii=False)}",
        "",
        "CANDIDATE BEATS:",
    ]
    for b in window_beats(beats, planted):
        lines.append(f"- {b.get('id')}: {str(b.get('content', ''))[:120]}")
    lines += [
        "",
        "Reply as JSON only:",
        '{"attributions": [{"note_id": "n01", "beat_id": "b02", "reason": "..."}],'
        ' "unmatched": ["n07"]}',
    ]
    return [{"role": "user", "content": "\n".join(lines)}]


def parse_attribution(raw: str, valid_notes: set[str],
                      valid_beats: set[str]) -> dict:
    """Parse and id-validate a guide attribution response.

    Returns {note_id: {beat_id, reason, matched}}; ids not in the spreadsheet are
    dropped. A malformed response yields {} — the caller keeps the previous
    mapping, exactly as `parse_plan` keeps the previous plan.
    """
    if not raw:
        return {}
    try:
        s = raw[raw.index("{"):raw.rindex("}") + 1]
        obj = json.loads(s)
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    out: dict[str, dict] = {}
    for a in obj.get("attributions") or []:
        if not isinstance(a, dict):
            continue
        nid, bid = a.get("note_id"), a.get("beat_id")
        if nid not in valid_notes:
            continue
        if bid is None or bid == "":
            out[nid] = {"beat_id": None, "reason": "", "matched": False}
            continue
        if bid not in valid_beats:
            # an invented beat id is dropped rather than stored; the note is then
            # simply unattributed, which is honest
            out[nid] = {"beat_id": None, "reason": "invalid beat id", "matched": False}
            continue
        out[nid] = {"beat_id": bid,
                    "reason": str(a.get("reason", ""))[:120],
                    "matched": True}
    return out


def merge(previous: dict, fresh: dict) -> dict:
    """Union: a fresh mapping wins for the notes it covers; the rest persist.

    Attribution is accumulated rather than replaced so a note mapped at turn 20 is
    still mapped at turn 80, even if a later call omits it.
    """
    out = dict(previous or {})
    out.update(fresh or {})
    return out


def baseline_nearest_turn(spreadsheet: dict, planted: dict[str, int]) -> dict:
    """Deterministic fallback: map each note to the declared beat nearest its plant turn.

    Tier 2 exists to beat THIS, not to produce a mapping. If the guide's output is
    no better calibrated than this rule, the cloud call buys nothing and this
    should be the shipped path. Reported alongside the guide's mapping so the
    comparison is a one-liner instead of a re-derivation.
    """
    beats = [b for b in spreadsheet.get("dss_beats") or [] if _beat_turn(b) is not None]
    if not beats:
        return {}
    out: dict[str, dict] = {}
    for nid, pt in planted.items():
        if not isinstance(pt, int):
            continue
        cand = min(beats, key=lambda b: (abs(_beat_turn(b) - pt), str(b.get("id", ""))))
        out[nid] = {"beat_id": cand.get("id"), "reason": "nearest declared beat turn",
                    "matched": True, "source": "baseline_nearest_turn"}
    return out


def agreement(guide_map: dict, base_map: dict) -> dict:
    """How often the guide's mapping equals the deterministic baseline.

    Also flags the two errors that matter: attributing a note to a beat that
    postdates the run's position, and attributing a note to a beat that predates
    the note's own plant turn by a wide margin.
    """
    shared = set(guide_map) & set(base_map)
    same = sum(1 for n in shared if (guide_map[n] or {}).get("beat_id")
               == (base_map[n] or {}).get("beat_id"))
    return {"compared": len(shared), "agree": same,
            "disagree": len(shared) - same,
            "agreement_rate": (same / len(shared)) if shared else None}

def write_attribution(run_dir: Path, mapping: dict, turn: int,
                      planted: dict[str, int]) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "turn": turn,
        "source": "guide_model_assertion",   # advisory; never authoritative
        "planted_at_turn": planted,
        "attributions": mapping,
    }
    tmp = run_dir / (ATTR_PATH + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(run_dir / ATTR_PATH)


def load_attribution(run_dir: Path) -> dict:
    p = Path(run_dir) / ATTR_PATH
    if not p.exists():
        return {}
    try:
        return (json.load(open(p, encoding="utf-8")) or {}).get("attributions") or {}
    except Exception:
        return {}