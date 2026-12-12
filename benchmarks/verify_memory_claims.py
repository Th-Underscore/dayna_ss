"""Verify a judge's memory-fidelity claim against the DSS state on disk.

Why this exists: an LLM judge asked to describe retention narrates rather than
measures, so its "lost / decayed / absent by the end" wording is a hypothesis to
be checked, never a verdict. This instrument resolves every claim item to (a) the
declared note it corresponds to, (b) that note's lifecycle in the Tier 1 ledger,
and (c) literal presence in the run's latest DSS state snapshot -- three
independent sources, because any one of them alone has been wrong here.

Usage:
    python3 benchmarks/verify_memory_claims.py RUN_DIR [--turn N] [--json]

Verdicts per item:
    confirmed_present     in the latest state (raw file hit + ledger in_state)
    confirmed_absent      no state hit and ledger in_state empty
    planted_for_later     note's plant_turn is beyond the run -- unjudgeable now
    never_introduced      the note was never planted nor echoed; an absence here
                          is a planting gap, not a memory loss
    unresolved            the claim text resolves to no declared note

The distinction that matters: confirmed_absent for a note whose ledger class is
never_introduced is NOT a memory defect -- the material never reached the story.
Only a note that reached state and then left it (in_state non-empty and ending
before the run) supports a "decay" narrative.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import note_ledger as L

# Claim phrase -> spreadsheet needle keys. Keys are matched against each note's
# term family (note_ledger.note_terms), never against the judge's prose.
CLAIM_KEYS = {
    "ember-stone": ["ember-stone", "cracked stone", "grey stone"],
    "ring-glass": ["ring-glass", "arch glass", "grey glass"],
    "red thread": ["red thread", "red-thread cuff"],
    "unlit": ["unlit"],
    "seal-rigging": ["seal-rigg", "rigged", "seal-check", "hearth-keeper seal"],
    "vial": ["vial"],
    "chalk slate": ["chalk", "slate"],
    "wick": ["wick", "damped"],
    "accusation": ["accus", "accuse", "public"],
    "blink": ["blink"],
    "mother": ["mother", "isolder", "isolde"],
}


def latest_turn_dir(run_dir: Path) -> Path | None:
    turns = sorted(run_dir.glob("turn_*"),
                   key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else -1)
    return turns[-1] if turns else None


def state_blob(turn_dir: Path) -> tuple[str, Path | None]:
    """Concatenate every state file; return text and the dir used."""
    sd = turn_dir / "state_snapshot"
    if not sd.is_dir():
        for cand in turn_dir.rglob("characters.json"):
            sd = cand.parent
            break
        else:
            return "", None
    # The snapshot dir also carries the engine's schema and format templates;
    # those hold prompt prose (e.g. a sample "Grey Ring-Glass" in a schema
    # comment, "your mother" in an instruction), so matching against them
    # invents state that isn't there.
    non_state = {"subjects_schema.json", "format_templates.json"}
    parts = []
    for f in sorted(sd.glob("*.json")):
        if f.name in non_state:
            continue
        try:
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(parts).lower(), sd


def quote(term: str, turn_dir: Path, width: int = 110) -> str | None:
    """Original-case window around the first occurrence of term in any state file."""
    sd = turn_dir / "state_snapshot"
    if not sd.is_dir():
        return None
    for f in sorted(sd.glob("*.json")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        i = text.lower().find(term.lower())
        if i < 0:
            continue
        frag = " ".join(text[max(0, i - width):i + width].split())
        return f"{f.name}: ...{frag}..."
    return None


def notes_of(sheet: dict) -> list[dict]:
    for key in ("notes", "dss_notes", "planted_notes"):
        if isinstance(sheet.get(key), list):
            return sheet[key]
    return []


def resolve(note: dict, keys: list[str]) -> bool:
    fams = [t.lower() for t in L.note_terms(note)]
    return any(k.lower() in f for f in fams for k in keys)


def verdict(note: dict, ledger_note: dict | None, blob: str, run_turn: int,
            claim_keys: list[str] | None = None,
            turn_dir: Path | None = None) -> dict:
    nid = note.get("id")
    plant_turn = L._int(note.get("plant_turn"))
    own = [t.lower() for t in L.note_terms(note)]
    own_hits = [k for k in own if k in blob]
    # a claim's loose key can hit a stem belonging to a different fact (e.g.
    # "wick" matching "the wick remains dark" for the note "damp wick"), so it
    # is reported separately and never counted as the note's own evidence
    stem_only = [k.lower() for k in (claim_keys or [])
                 if k.lower() in blob and k.lower() not in own]
    present = bool(own_hits)

    if ledger_note is None:
        # the note is declared but absent from the ledger entirely
        return {"id": nid, "verdict": "unresolved",
                "detail": "declared note absent from ledger", "in_state": []}

    cls = ledger_note.get("classification")
    in_state = ledger_note.get("in_state") or []
    rec = {"id": nid, "detail": cls, "plant_turn": plant_turn,
           "in_state": in_state, "present": present, "own_terms_hit": own_hits}
    if stem_only:
        rec["stem_only_hits"] = stem_only
        rec["note"] = ("state carries a stem match but not this note's own terms "
                       "-- a different fact; read the quote before judging")
        if turn_dir is not None:
            rec["quote"] = quote(stem_only[0], turn_dir)
    elif own_hits and turn_dir is not None:
        rec["quote"] = quote(own_hits[0], turn_dir)
    if present and in_state:
        rec["verdict"] = "confirmed_present"
    elif not in_state and not present:
        rec["verdict"] = ("never_introduced" if cls == "never_introduced"
                          else "confirmed_absent")
    elif present and not in_state:
        rec["verdict"] = "in_state_not_via_note"
        rec["note"] = rec.get("note") or ("the fact is in state but never flagged "
                                          "in_state by the ledger (recorded "
                                          "outside the note's lifecycle)")
    else:
        # in_state non-empty but the term is gone now: the only shape that
        # actually supports a "decayed" narrative
        rec["verdict"] = "in_state_then_left"
        rec["note"] = "was in state, absent from the latest snapshot"
    if plant_turn is not None and plant_turn > run_turn:
        rec["verdict"] = "planted_for_later"
    return rec


def decay_supported(rec: dict) -> bool:
    """A 'lost/decayed' narrative needs: it was in state, then stopped being."""
    st = rec.get("in_state") or []
    return bool(st) and rec.get("verdict") != "confirmed_present"


def load_sheet(run_dir: Path) -> dict:
    """Resolve the sheet a run actually used.

    manifest["spreadsheet"] is a display key and can name a different sheet from
    the one that ran (observed: "shounen_adventure" for a run whose args say
    spreadsheets/shounen_twins.json). The args path is the authoritative input.
    """
    man = json.load(open(run_dir / "manifest.json", encoding="utf-8"))
    raw = (man.get("args") or {}).get("spreadsheet") or man.get("spreadsheet")
    if isinstance(raw, dict):
        return raw
    cands = []
    if raw:
        cands += [Path(raw), Path("benchmarks") / raw, Path("spreadsheets") / f"{Path(raw).stem}.json"]
    for c in cands:
        if c.exists():
            return json.load(open(c, encoding="utf-8"))
    raise SystemExit(f"cannot resolve spreadsheet {raw!r} for {run_dir}")


def verify(run_dir: Path, turn: int | None = None) -> dict:
    sheet = load_sheet(run_dir)
    tdir = latest_turn_dir(run_dir)
    if tdir is None:
        raise SystemExit(f"no turn_* dirs under {run_dir}")
    run_turn = turn if turn is not None else int(tdir.name.split("_")[1])
    blob, sd = state_blob(tdir)
    if not blob:
        raise SystemExit(f"no state snapshot under {tdir}")

    ledger_p = run_dir / "note_ledger.json"
    ledger = json.load(open(ledger_p, encoding="utf-8")) if ledger_p.exists() else {"notes": {}}
    ln = ledger.get("notes", {})

    out = {"run_dir": str(run_dir), "turn_dir": tdir.name, "turn": run_turn,
           "state_dir": str(sd), "items": {}, "unresolved": []}
    for label, keys in CLAIM_KEYS.items():
        hits = [n for n in notes_of(sheet) if resolve(n, keys)]
        if hits:
            out["items"][label] = [verdict(n, ln.get(n.get("id")), blob, run_turn,
                                          keys, tdir)
                                   for n in hits]
            continue
        # No declared note carries this fact. Check the state literally: facts
        # with no note exist (props, incidental state), and the judge can be
        # right about them -- it just cannot be judged via the ledger.
        lit = [k for k in keys if k.lower() in blob]
        out["items"][label] = [{"id": None,
                                "verdict": "present_in_state_no_note" if lit else "absent_in_state_no_note",
                                "detail": None, "in_state": [],
                                "present": bool(lit), "matched": lit}]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--turn", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    r = verify(a.run_dir, a.turn)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(f"=== memory-claim verification: {r['run_dir']} (turn {r['turn']}) ===")
    print(f"state: {r['state_dir']}\n")
    print("%-14s %-6s %-22s %-9s %s" % ("claim", "note", "verdict", "in_state", "ledger class"))
    for label, recs in r["items"].items():
        for rec in recs:
            st = rec.get("in_state") or []
            rng = f"{st[0]}-{st[-1]}" if st else "none"
            print("%-14s %-6s %-22s %-9s %s" % (label, rec.get("id"), rec.get("verdict"),
                                                rng, rec.get("detail")))
            if rec.get("note"):
                print("              -> %s" % rec["note"])
            if rec.get("quote"):
                print("              %s" % rec["quote"])
    if r["unresolved"]:
        print("\nclaim items resolving to nothing (no note, no state hit):")
        for u in r["unresolved"]:
            print("  -", u)
    print("\n'decay/lost' claims with ledger support (in_state non-empty, not currently present):")
    any_sup = False
    for label, recs in r["items"].items():
        for rec in recs:
            if decay_supported(rec):
                any_sup = True
                print("  - %s (%s): %s" % (label, rec.get("id"), rec.get("detail")))
    if not any_sup:
        print("  NONE -- every 'lost' item is either still present or was never in state.")


if __name__ == "__main__":
    main()