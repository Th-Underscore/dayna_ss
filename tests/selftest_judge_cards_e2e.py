"""End-to-end for the judge card contract.

Two halves: the prompt the model would receive (rendered by production
build_judge_messages, so the wording is what ships), and the worker-side
validation that decides what survives into a score.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import long_horizon_soak as S
import memory_cards as M
from example_fixtures import example_sheet

CHECKS: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))


SHEET = json.load(open(example_sheet(), encoding="utf-8"))

CARDS = [
    {"id": "n01", "terms": ["ember-stone", "cracked stone", "grey stone"],
     "plant_turn": 2, "planted_turn": 1, "recall_due": 88, "bucket": "retention_ok",
     "retained": True, "judgeable": True,
     "turns": {"in_state": [8, 9, 10], "in_prose": [13], "in_context": [9], "in_input": [1]}},
    {"id": "n02", "terms": ["ring-glass", "the arch glass", "grey glass"],
     "plant_turn": 3, "planted_turn": 0, "recall_due": 90, "bucket": "dss_write_side",
     "retained": False, "judgeable": False,
     "turns": {"in_state": [], "in_prose": [1], "in_context": [], "in_input": [1]}},
]
REPLY = "the phantom frost of our mother's unlit stone blooming in my chest"


def validate(verdict: dict, reply: str, cards: list[dict] | None = None) -> dict:
    """Mirror of the worker's card validation; memory_cards stays the source."""
    cards = cards or CARDS
    acc, rej = [], []
    for v in verdict.get("memory_usage_checks") or []:
        c = next((c for c in cards if c.get("id") == (v or {}).get("id")), None)
        if c is None:
            rej.append({"id": (v or {}).get("id"), "reason": "unknown_card"})
            continue
        r = M.validate_verdict(c, v, reply or "")
        (acc if r["ok"] else rej).append(
            {"id": c["id"], "usage": (r.get("sanitized") or {}).get("usage"),
             "scored": bool((r.get("sanitized") or {}).get("scored")),
             "reason": r.get("reason"), "quote": (v or {}).get("quote")})
    verdict["memory_usage_checks"] = acc
    if rej:
        verdict["memory_usage_rejected"] = rej
    if acc:
        verdict["memory_usage"] = M.score(
            cards, {a["id"]: {"usage": a["usage"]} for a in acc})
    return verdict


def main():
    # ---- 1. the prompt the model receives ----
    msgs = S.build_judge_messages(SHEET, [], [], [("u", "r")], "(no state)", REPLY,
                                cards=CARDS)
    blob = json.dumps(msgs)
    check("the prompt states presence is already settled", "ALREADY verified" in blob)
    check("the prompt offers the closed vocabulary", "appropriately_omitted" in blob)
    check("the prompt warns off non-retained facts",
          "do not treat their absence as a memory failure" in blob)
    check("a write-side-gap card is never shown to the judge", "n02 (ring-glass" not in blob)
    check("a retained card is shown with its terms",
          "n01 (ember-stone | cracked stone" in blob)
    check("no cards means no card block",
          "RETAINED FACT CARDS" not in json.dumps(
              S.build_judge_messages(SHEET, [], [], [("u", "r")], "s", REPLY)))

    # ---- 2. acceptance ----
    out = validate({"memory_usage_checks": [
        {"id": "n01", "usage": "used",
         "quote": "phantom frost of our mother's unlit stone"}]}, REPLY)
    check("a real reply quote is accepted", bool(out.get("memory_usage_checks")))
    check("an accepted verdict is scored",
          (out.get("memory_usage") or {}).get("memory_usage") == 1.0, str(out.get("memory_usage")))

    # ---- 3. fabricated quote: rejected, never scored ----
    out = validate({"memory_usage_checks": [
        {"id": "n01", "usage": "used",
         "quote": "Isolde warned the twins to hide their ember-stone"}]}, REPLY)
    check("a fabricated quote is rejected", not out.get("memory_usage_checks"))
    check("its reason is recorded, not swallowed",
          out["memory_usage_rejected"][0]["reason"] == "quote_absent_from_reply",
          str(out.get("memory_usage_rejected")))
    check("a rejected verdict leaves no score", "memory_usage" not in out)

    # ---- 4. words outside the enum cannot enter the record ----
    for word in ("decayed", "lost", "absent_by_the_end", "forgotten"):
        out = validate({"memory_usage_checks": [{"id": "n01", "usage": word}]}, REPLY)
        check(f"{word!r} is rejected by kind, not by paraphras",
              not out.get("memory_usage_checks")
              and out["memory_usage_rejected"][0]["reason"] == "usage_outside_closed_enum")

    # ---- 5. invented ids are dropped, not matched to a real card ----
    out = validate({"memory_usage_checks": [{"id": "n99", "usage": "missed"}]}, REPLY)
    check("an invented note id is rejected as unknown_card",
          out["memory_usage_rejected"][0]["reason"] == "unknown_card")

    # ---- 6. scoring stays separate from the excluded fact ----
    out = validate({"memory_usage_checks": [
        {"id": "n01", "usage": "used", "quote": "phantom frost"},
        {"id": "n02", "usage": "missed", "quote": "anything"}]}, REPLY)
    mu = out.get("memory_usage") or {}
    kept = out.get("memory_usage_checks") or []
    check("a non-judgeable card's verdict is recorded but never scored",
          any(a["id"] == "n02" and a.get("scored") is False for a in kept), str(kept))
    check("only the judgeable card moved the score",
          mu.get("memory_usage_basis", {}).get("answered") == 1, str(mu))
    check("excluded facts still appear as their own bucket",
          mu.get("memory_retention_buckets", {}).get("dss_write_side") == 1, str(mu))

    for name, ok, detail in CHECKS:
        print(("PASS  " if ok else "FAIL  ") + name + ((" | " + detail) if detail and not ok else ""))
    bad = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS)-len(bad)}/{len(CHECKS)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()