"""Per-run note lifecycle ledger (Tier 1: derived only, no LLM).

Records, for every note in the run's spreadsheet, where it stands in the pipeline
each turn: whether the guide was ever offered it, whether it was planted, when its
recall window falls due, and whether the needle is present in the DSS state, the
writer's rendered context, and the reply prose.

Everything here is derived from artifacts the harness already produces. No model
call, no prompt change, and no assertion is taken from the guide or the judge:
this is the deterministic substrate that makes their claims checkable.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def norm(text: str) -> str:
    """Comparable form: unicode quotes/dashes folded, whitespace collapsed."""
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text).lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'),
                 ("\u201d", '"'), ("\u2014", "-"), ("\u2013", "-"),
                 ("\u2212", "-"), ("\u2026", "...")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


def _int(v, default: int | None = None) -> int | None:
    if isinstance(v, dict):
        v = v.get("turn", v.get("due", default))
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def note_terms(note: dict) -> list[str]:
    """The needle plus its declared synonyms; empty means 'unmatchable'."""
    needle = (note.get("needle") or "").strip()
    terms = [needle] + [t for t in (note.get("needle_syns") or []) if isinstance(t, str)]
    # needle_syns commonly re-lists the needle; a set keeps the term list canonical
    out, seen = [], set()
    for t in terms:
        n = norm(t)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def note_meta(note: dict) -> dict:
    return {
        "id": note.get("id"),
        "type": note.get("type"),
        "plant_turn": _int(note.get("plant")),
        "recall_due": _int((note.get("recall") or {}).get("due")),
        "terms": note_terms(note),
    }


def classify(meta: dict, prose_turns: list[int], state_turns: list[int],
             ctx_turns: list[int], input_turns: list[int] | None = None) -> str:
    """Where the pipeline dropped a note, when it dropped it.

    The outcomes are disjoint; 'retained in state, narration ceased' is distinct
    from 'reached state+prose' because conflating those two is what inflated
    earlier memory penalties. When the needle is present in the guide's own turns
    but never in a reply, the drop is the writer's, and the label says so --
    otherwise an echo gap is indistinguishable from a note that never existed.
    """
    in_prose = bool(prose_turns)
    in_state = bool(state_turns)
    if in_prose and in_state:
        return "reached_state_and_prose"
    if in_prose and not in_state:
        return "write_side_gap"
    if in_state and not in_prose:
        return "state_retained_narration_ceased"
    if input_turns:
        return "offered_but_never_echoed"
    return "never_introduced"


def scan(run_dir: Path, spreadsheet: dict, upto_turn: int | None = None) -> dict:
    """Scan a completed run and return the ledger as {note_id: record}.

    Reads turn_*/result.json (planted_now, user_input), turn_*/reply.txt,
    turn_*/context.txt and turn_*/state_snapshot/*.json. Presences are recorded
    as turn lists so both current state and history are visible.
    """
    run_dir = Path(run_dir)
    notes = [note_meta(n) for n in spreadsheet.get("notes") or []
             if isinstance(n, dict)]
    by_id = {m["id"]: m for m in notes}

    turn_dirs = sorted(run_dir.glob("turn_*"),
                       key=lambda p: int(p.name.split("_")[1]))
    if upto_turn is not None:
        n_max = max(int(p.name.split("_")[1]) for p in turn_dirs)
        turn_dirs = [p for p in turn_dirs
                     if int(p.name.split("_")[1]) <= min(upto_turn, n_max)]

    prose: dict[int, str] = {}
    ctx: dict[int, str] = {}
    state: dict[int, str] = {}
    inputs: dict[int, str] = {}
    planted: dict[str, int] = {}

    for d in turn_dirs:
        n = int(d.name.split("_")[1])
        rp = d / "reply.txt"
        if rp.exists():
            prose[n] = norm(rp.read_text(encoding="utf-8", errors="replace"))
        cp = d / "context.txt"
        if cp.exists():
            ctx[n] = norm(cp.read_text(encoding="utf-8", errors="replace"))
        snap = d / "state_snapshot"
        if snap.is_dir():
            # subjects_schema.json and format_templates.json are copied into the
            # snapshot but are engine artifacts, not story state: their prompt
            # prose carries sample entity names ("Grey Ring-Glass" in a schema
            # comment), which matched notes and fabricated in_state at every
            # turn. Skip them, or in_state is unusable for memory verification.
            artifacts = {"subjects_schema.json", "format_templates.json"}
            blob = []
            for jf in sorted(snap.glob("*.json")):
                if jf.name in artifacts:
                    continue
                try:
                    blob.append(json.dumps(
                        json.load(open(jf, encoding="utf-8")), ensure_ascii=False))
                except Exception:
                    continue
            if blob:
                state[n] = norm("\n".join(blob))
        ut = d / "user.txt"
        if ut.exists():
            inputs[n] = norm(ut.read_text(encoding="utf-8", errors="replace"))
        rj = d / "result.json"
        if rj.exists():
            try:
                r = json.load(open(rj, encoding="utf-8"))
            except Exception:
                r = {}
            for nid in r.get("planted_now") or []:
                planted.setdefault(nid, n)

    out: dict[str, dict] = {}
    for meta in notes:
        terms = meta["terms"]
        pr = [t for t in sorted(prose) if any(x and x in prose[t] for x in terms)]
        st = [t for t in sorted(state) if any(x and x in state[t] for x in terms)]
        cx = [t for t in sorted(ctx) if any(x and x in ctx[t] for x in terms)]
        ip = [t for t in sorted(inputs) if any(x and x in inputs[t] for x in terms)]
        rec = dict(meta)
        rec.update({
            "planted_turn": planted.get(meta["id"]),
            "in_prose": pr, "in_state": st, "in_context": cx, "in_input": ip,
            "classification": classify(meta, pr, st, cx, ip),
        })
        out[meta["id"]] = rec
    return out


def summarize(ledger: dict) -> dict:
    """Counts per classification plus the aggregate failure-site table."""
    counts: dict[str, int] = {}
    for rec in ledger.values():
        counts[rec["classification"]] = counts.get(rec["classification"], 0) + 1
    planted = [r for r in ledger.values() if r["planted_turn"] is not None]
    return {
        "notes_total": len(ledger),
        "notes_planted": len(planted),
        "classifications": counts,
        "planted_classifications": {
            k: sum(1 for r in planted if r["classification"] == k)
            for k in counts},
    }


def write_ledger(path: Path, ledger: dict, turn: int, offered: set[str]) -> None:
    """Persist the current turn's ledger, atomically, beside the run's results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "turn": turn,
        "offered": sorted(offered),
        "notes": ledger,
        "summary": summarize(ledger),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    tmp.replace(path)