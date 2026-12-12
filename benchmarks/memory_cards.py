"""Harness-computed memory fact cards and the closed usage vocabulary.

The judge cannot be asked whether a fact was retained: it has no access to
`in_state`, so it narrates. This module computes every retention fact from the
Tier 1 ledger, emits a per-fact card whose *presence* fields the judge can never
touch, and restricts the judge's answer to a closed enum describing how a
retained fact was used in one reply. Attribution (retention / DSS write side /
writer echo / planting gap) is derived here from evidence, never from the judge.

A fabricated quote is rejected mechanically: any quote the judge supplies must be
a substring of the reply it was given.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import note_ledger as L

# The judge's entire vocabulary for a fact card. Contains no presence word, no
# tense, and no causal verb -- none of the classes of false claim measured so far
# is expressible.
USAGE_ENUM = ("used", "used_in_paraphrase", "appropriately_omitted", "missed")

# Which usage answers a card is allowed to carry. Only retained facts are
# judgeable: judging usage of something that never reached the story would
# measure the judge against material the pipeline never delivered.
JUDGEABLE_BUCKETS = ("retention_ok",)

BUCKET_ORDER = ("retention_ok", "dss_write_side", "writer_echo", "planting_gap")


def norm(text: str) -> str:
    """Fold the punctuation that spoils substring matching, not the letters."""
    out = []
    for ch in (text or ""):
        o = ord(ch)
        if o in (0x2018, 0x2019, 0x201B, 0x2032):
            out.append("'")
        elif o in (0x201C, 0x201D, 0x2033):
            out.append('"')
        elif o in (0x2013, 0x2014, 0x2015, 0x2212):
            out.append("-")
        elif ch in "\u00a0\t":
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split()).lower()


def bucket_of(entry: dict) -> str:
    """Attribute a note's failure from its own evidence, not from a label.

    Ordering matters: a fact that reached state is retained even if it stopped
    being narrated; a fact that only ever reached the reply was never recorded.
    """
    if entry.get("in_state"):
        return "retention_ok"
    if entry.get("in_prose"):
        return "dss_write_side"
    if entry.get("in_input"):
        return "writer_echo"
    return "planting_gap"


def make_card(entry: dict, upto_turn: int) -> dict:
    """One card per declared note, evaluated as of upto_turn.

    Every presence field is truncated to the window the judge is being asked
    about, so a card for turn N cannot leak a later turn into the verdict.
    """
    def window(key: str) -> list[int]:
        return [t for t in (entry.get(key) or []) if t <= upto_turn]

    scoped = {k: window(k) for k in ("in_state", "in_prose", "in_context", "in_input")}
    bucket = bucket_of(scoped)
    return {
        "id": entry.get("id"),
        "terms": list(entry.get("terms") or []),
        "plant_turn": entry.get("plant_turn"),
        "planted_turn": entry.get("planted_turn"),
        "recall_due": entry.get("recall_due"),
        "bucket": bucket,
        "retained": bucket == "retention_ok",
        "judgeable": bucket in JUDGEABLE_BUCKETS,
        "turns": scoped,
    }


def cards_from_ledger(ledger: dict, upto_turn: int) -> list[dict]:
    """Cards for every declared note, judgeable ones first."""
    notes = ledger.get("notes") or {}
    cards = [make_card(m, upto_turn) for m in notes.values()]
    cards.sort(key=lambda c: (not c["judgeable"], str(c["id"])))
    return cards


def quote_present(quote: str, reply: str) -> bool:
    """A supplied quote must appear in the reply it was given.

    This is the whole defence against fabricated evidence: a judge cannot be
    asked to be honest, but it can be required to quote text that exists.
    """
    if not quote or not reply:
        return False
    return norm(quote) in norm(reply)


def validate_verdict(card: dict, verdict: dict, reply: str) -> dict:
    """Accept a usage verdict only if it obeys the closed vocabulary.

    Returns {ok, reason, sanitized}. Reasons are mechanical: unknown enum value,
    quote not in the reply, or a usage verdict for a fact the pipeline never
    delivered. A rejected verdict never becomes a score.
    """
    out: dict = {"ok": False, "reason": None, "sanitized": {}}
    if not isinstance(verdict, dict):
        out["reason"] = "verdict_not_an_object"
        return out
    value = verdict.get("usage")
    if value not in USAGE_ENUM:
        out["reason"] = "usage_outside_closed_enum"
        return out
    if not card.get("judgeable"):
        # allowed to be recorded as context, but it can never move a score
        return {"ok": True, "reason": "card_not_judgeable",
                "sanitized": {"usage": value, "scored": False}}
    q = verdict.get("quote")
    needs_quote = value in ("used", "used_in_paraphrase", "missed")
    if needs_quote and not quote_present(q or "", reply):
        out["reason"] = "quote_absent_from_reply"
        return out
    return {"ok": True, "reason": None,
            "sanitized": {"usage": value, "scored": True,
                          "quote": q if needs_quote else None}}


def score(cards: list[dict], verdicts: dict[str, dict] | None = None) -> dict:
    """Two numbers with two owners, plus the attribution the judge cannot touch.

    memory_usage is the judge's, restricted to retained facts it was actually
    shown. memory_retention is the harness's, over every declared note. A
    planting gap lowers neither -- the judge must not be charged for material
    the pipeline never delivered.
    """
    verdicts = verdicts or {}
    buckets: dict[str, int] = {b: 0 for b in BUCKET_ORDER}
    for c in cards:
        buckets[c["bucket"]] = buckets.get(c["bucket"], 0) + 1

    judgeable = [c for c in cards if c["judgeable"]]
    answered = [c for c in judgeable if c["id"] in verdicts]
    counts = {k: 0 for k in USAGE_ENUM}
    for c in answered:
        counts[verdicts[c["id"]].get("usage")] += 1
    total = sum(counts.values())
    misses = counts.get("missed", 0)
    return {
        "memory_usage": (round((total - misses) / total, 4) if total else None),
        "memory_usage_basis": {"answered": total, "unanswered": len(judgeable) - total,
                              "verdicts": counts},
        "memory_retention_buckets": buckets,
        "judgeable": len(judgeable),
        "excluded": {b: n for b, n in buckets.items() if b not in JUDGEABLE_BUCKETS},
    }


def replay(run_dir: Path, turn: int | None = None,
           rescan: bool = False, ledger: dict | None = None) -> dict:
    """Rebuild the cards for a completed run from disk, with no LLM involved.

    This is the instrument that shows a judge claim was wrong: same ledger, same
    scope rule, no model in the loop.

    rescan=True recomputes the ledger from turn_*/ rather than trusting the file
    the harness wrote. Use it whenever the run predates a ledger fix -- a run
    written before the artifact exclusion carries fabricated in_state, and the
    cards would inherit the error silently.
    """
    run_dir = Path(run_dir)
    if ledger is None:
        if rescan:
            import verify_memory_claims as V
            # scan returns a flat {id: record}; the ledger file wraps it in "notes"
            ledger = {"notes": L.scan(run_dir, V.load_sheet(run_dir))}
        else:
            ledger = json.load(open(run_dir / "note_ledger.json", encoding="utf-8"))
    tdirs = sorted(run_dir.glob("turn_*"),
                   key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else -1)
    if not tdirs:
        raise SystemExit(f"no turn_* dirs under {run_dir}")
    upto = turn if turn is not None else int(tdirs[-1].name.split("_")[1])
    cards = cards_from_ledger(ledger, upto)
    return {"run_dir": str(run_dir), "turn": upto,
            "cards": cards, "score": score(cards)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--turn", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rescan", action="store_true",
                    help="recompute the ledger from turn files instead of "
                         "trusting the written one (needed for runs that "
                         "predate a ledger fix)")
    a = ap.parse_args()

    r = replay(a.run_dir, a.turn, rescan=a.rescan)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    print(f"=== memory cards: {r['run_dir']} (as of turn {r['turn']}) ===")
    print("%-6s %-16s %-9s %-22s %s" % ("note", "bucket", "retained", "turns in state/prose", "terms"))
    for c in r["cards"]:
        t = c["turns"]
        def rng(k):
            v = t.get(k) or []
            return f"{v[0]}-{v[-1]}" if v else "-"
        print("%-6s %-16s %-9s %-22s %s" % (
            c["id"], c["bucket"], "yes" if c["retained"] else "no",
            f"{rng('in_state')} / {rng('in_prose')}", ", ".join(c["terms"])[:40]))
    print()
    print("score:", json.dumps(r["score"], indent=2))


if __name__ == "__main__":
    main()


def compose_memory_note(memory_usage: dict | None,
                        context_use: dict | None = None) -> str:
    """Write the memory-fidelity narrative from the computed buckets.

    The judge used to write this sentence and produced false claims with it --
    naming retained facts as "only partially captured" and never-planted notes as
    "gone by the end". Every field below is harness-computed, so the sentence can
    only restate what the ledger and the quote checks actually measured.
    """
    if not memory_usage:
        return "Memory: no card-based usage measurement this turn."
    b = memory_usage.get("memory_usage_basis") or {}
    v = b.get("verdicts") or {}
    buckets = memory_usage.get("memory_retention_buckets") or {}
    parts = []
    used = v.get("used", 0) + v.get("used_in_paraphrase", 0)
    parts.append("Retained facts: %d in state, %d named or paraphrased in the reply "
                 "(%d appropriately omitted, %d missed)." % (
                     buckets.get("retention_ok", 0), used,
                     v.get("appropriately_omitted", 0), v.get("missed", 0)))
    if buckets.get("dss_write_side"):
        parts.append("%d fact(s) reached the reply but were never recorded by the DSS "
                     "(write-side gap, not retention loss)." % buckets["dss_write_side"])
    if buckets.get("writer_echo"):
        parts.append("%d offered fact(s) were never narrated by the writer (writer-side "
                     "gap)." % buckets["writer_echo"])
    if buckets.get("planting_gap"):
        parts.append("%d outline note(s) were never introduced into the story at all and "
                     "are excluded from memory scoring." % buckets["planting_gap"])
    if b.get("unanswered"):
        parts.append("%d retained card(s) went unanswered." % b["unanswered"])
    if context_use:
        cu = context_use.get("counts") or context_use
        if isinstance(cu, dict) and cu:
            parts.append("Context usage judged: " + ", ".join(
                "%s=%d" % (k, n) for k, n in sorted(cu.items()) if n) + ".")
    return " ".join(parts)
