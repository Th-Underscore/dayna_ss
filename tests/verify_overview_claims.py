"""Independent check of the recurring rolling-overview claims about Kira Hakari:
"habitual verbatim self-repetition" and "a decaying memory state that lost most early
planted details".

No judge scores are read. Two measurements over raw artifacts only:

1. self-repetition — for each turn's reply, how much of it is verbatim text that also
   appears in (a) any earlier reply, (b) the system context it was given, (c) an
   earlier user input. Reported per turn and as a run-level mean, plus the single most
   repeated reply n-gram.
2. memory decay — for every planted note in the spreadsheet, whether the note's primary
   needle is present in (a) the turn's DSS state snapshot, (b) the turn's rendered
   context.txt, (c) any reply so far. Retention is tracked by turns-since-plant so an
   early-planted note's curve is visible.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "benchmarks/runs/shounen_adventure__9c690aae"
SHEET = ROOT / "benchmarks/spreadsheets/shounen_twins.json"
NGRAM = 8
WORDS = re.compile(r"[a-z']+")


def words(text):
    return WORDS.findall((text or "").lower())


def ngrams(tokens, n=NGRAM):
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def norm_text(text):
    """Punctuation/unicode-insensitive comparable form (curly quotes, dashes)."""
    t = (text or "").lower()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
                 ("—", " "), ("–", " "), ("…", "...")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


def turns():
    out = []
    for d in sorted(RUN.glob("turn_*"), key=lambda p: int(p.name.split("_")[1])):
        n = int(d.name.split("_")[1])
        reply = d / "reply.txt"
        ctx = d / "context.txt"
        state = d / "state_snapshot"
        out.append((n,
                    reply.read_text(encoding="utf-8") if reply.exists() else "",
                    ctx.read_text(encoding="utf-8") if ctx.exists() else "",
                    sorted(state.glob("*.json")) if state.exists() else []))
    return out


def repetition(rows):
    """Verbatim overlap of each reply against earlier replies, its own context, and earlier inputs."""
    inputs = {}
    for p in sorted(RUN.glob("turn_*/result.json")):
        n = int(p.parent.name.split("_")[1])
        r = json.load(open(p, encoding="utf-8"))
        inputs[n] = norm_text(r.get("user_input") or "")
    prior_reply_grams = set()
    per_turn = []
    rep_counter = Counter()
    for n, reply, ctx, _ in rows:
        toks = words(norm_text(reply))
        grams = ngrams(toks)
        if not grams:
            continue
        ctx_grams = ngrams(words(norm_text(ctx)))
        own_input_grams = ngrams(words(norm_text(inputs.get(n, ""))))
        hit_ctx = len(grams & ctx_grams)
        hit_in = len(grams & own_input_grams)
        hit_prev = len(grams & prior_reply_grams)
        shared = grams & (ctx_grams | own_input_grams | prior_reply_grams)
        per_turn.append((n, len(grams), len(shared), hit_prev, hit_ctx, hit_in))
        for g in shared:
            rep_counter[g] += 1
        prior_reply_grams |= grams
    return per_turn, rep_counter


def _int(v, default=0):
    if isinstance(v, dict):
        v = v.get("turn", v.get("due", default))
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def notes():
    sheet = json.load(open(SHEET, encoding="utf-8"))
    out = []
    for item in sheet.get("notes", []) or []:
        if not isinstance(item, dict):
            continue
        needle = item.get("needle") or ""
        terms = [needle] + [t for t in (item.get("needle_syns") or []) if isinstance(t, str)]
        recall = item.get("recall") or {}
        out.append(dict(id=item.get("id"), plant=_int(item.get("plant")),
                        due=_int(recall.get("due")),
                        terms=[t for t in terms if t and t.strip()]))
    return out


def state_text(files):
    chunks = []
    for f in files:
        try:
            chunks.append(json.dumps(json.load(open(f, encoding="utf-8")), ensure_ascii=False))
        except Exception:
            continue
    return " ".join(chunks)


def main():
    rows = turns()
    print(f"run: {RUN.name} | {len(rows)} turns with replies/context/state")

    print("\n=== 1. verbatim self-repetition (8-word n-grams shared with earlier replies / context / inputs) ===")
    per, rep = repetition(rows)
    if not per:
        print("no replies")
        return 1
    tot_grams = sum(p[1] for p in per)
    tot_shared = sum(p[2] for p in per)
    tot_prev = sum(p[3] for p in per)
    tot_ctx = sum(p[4] for p in per)
    tot_in = sum(p[5] for p in per)
    print(f"{'turn':>4} {'grams':>6} {'verbatim':>9} {'%':>5} | from earlier replies | from context | from input")
    for n, g, s, pv, cx, ip in per:
        print(f"{n:>4} {g:>6} {s:>9} {100*s/g:>4.0f}% | {pv:>4} | {cx:>4} | {ip:>4}")
    print(f"\nrun totals: {tot_shared}/{tot_grams} n-grams are verbatim repeats ({100*tot_shared/tot_grams:.1f}%)")
    print(f"  of which: earlier replies {tot_prev} ({100*tot_prev/tot_grams:.1f}%), "
          f"system context {tot_ctx} ({100*tot_ctx/tot_grams:.1f}%), own input {tot_in} ({100*tot_in/tot_grams:.1f}%)")
    print("  most-repeated reply n-grams:")
    for g, c in rep.most_common(5):
        print(f"    x{c:>3}  {g[:88]}")

    print("\n=== 2. planted-note retention by turns since plant (state / context / prose) ===")
    ns = notes()
    if not ns:
        print("no notes in the spreadsheet")
        return 0
    last_state = {}
    prose_by_turn = {}
    for n, reply, ctx, files in rows:
        prose_by_turn[n] = norm_text(reply)
        if files:
            last_state[n] = norm_text(state_text(files))
    # state is cumulative in effect (an entry persists once written); a note counts as
    # "in state" from the first turn it appears onward
    state_seen = {note_id: [] for note_id in ns for note_id in [note_id["id"]]}
    print(f"{'id':>6} {'plant':>5} {'terms':<34} {'in state by':>11} {'in context by':>14} {'in prose':>9}")
    kept = []
    for note in ns:
        if not note["terms"]:
            continue
        pat = [norm_text(t).strip().lower() for t in note["terms"]]
        state_turn = ctx_turn = None
        prose_turns = []
        for n, reply, ctx, files in rows:
            hay_state = last_state.get(n, "")
            if state_turn is None and hay_state and any(p and p in hay_state for p in pat):
                state_turn = n
            if ctx_turn is None and any(p and p in norm_text(ctx) for p in pat):
                ctx_turn = n
            if any(p and p in prose_by_turn[n] for p in pat):
                prose_turns.append(n)
        early = note["plant"] <= 15
        print(f"{str(note['id']):>6} {note['plant']:>5} {', '.join(note['terms'])[:34]:<34} "
              f"{str(state_turn):>11} {str(ctx_turn):>14} {str(len(prose_turns)):>9}")
        if early:
            kept.append((note, state_turn, ctx_turn, len(prose_turns)))
    early_total = len(kept)
    early_state = sum(1 for _, s, _, _ in kept if s is not None)
    early_ctx = sum(1 for _, _, c, _ in kept if c is not None)
    early_prose = sum(1 for _, _, _, p in kept if p)
    print(f"\nnotes planted in the first 15 turns: {early_total}")
    print(f"  ever present in DSS state:  {early_state}/{early_total}")
    print(f"  ever present in context:  {early_ctx}/{early_total}")
    print(f"  ever echoed in prose:     {early_prose}/{early_total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())