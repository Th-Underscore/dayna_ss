"""Interleaved A/B replay of the two freeze arms, using each arm's real prompts.

Arm A (control, freeze off) and arm B (freeze on) both ran seed 705 and both wrote a turn
directory per turn. `context.txt` is byte-identical to the system message the engine sent
(verified against the oaiproxy capture), and `user.txt` is that turn's user input. Replaying
the two arms' real prompt sequences INTERLEAVED per turn means neither arm can inherit the
other's warm-cache state, which is what confounded the original side-by-side soak comparison.

TTFT is time-to-first-content-token, measured client-side. `cached` comes from the server's
usage block when reported; when absent it is left None rather than guessed.

Usage: python3 replay_ab_arms.py --control runs/shounen_adventure__8001f31d \
                                    --freeze runs/shounen_adventure__9e7332f1 --n 4
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

INSTR_FALLBACK = ("Write the next reply in character, following your instructions.\n\n"
                  "This is the latest user input:\n\n\"\"\"\n{user}\n\"\"\"")


def read_sse(resp, t0):
    """Returns (text, finish_reason, ttft_s, total_s, usage).

    ttft is time-to-first-CONTENT, not the first SSE byte: the 200 header fires before
    generation starts, so timing the first line measures the handshake, not the prefill.
    """
    content, finish, usage = [], None, {}
    ttft = None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except Exception:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        for ch in chunk.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                content.append(piece)
    return "".join(content), finish, ttft, time.monotonic() - t0, usage


def call(base, model, system, internal, prompt, params, timeout=900):
    # Only TTFT/prefill is under test, so cap generation hard: without these the model
    # spends its budget emitting a full reply, which dominates the call and buries the
    # measurement (measured: ~280 output tokens per call before this was set).
    messages = [{"role": "system", "content": system}] if system.strip() else []
    messages.extend(internal or [])
    messages.append({"role": "user", "content": prompt})
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True},
            "enable_thinking": False, "max_tokens": 16,
            "messages": messages}
    body.update({k: v for k, v in (params or {}).items() if k not in ("model", "messages")})
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return read_sse(resp, t0)


def internal_messages(pairs: list, max_exchanges: int = 0) -> list[dict]:
    """Verbatim port of LocalModel._engine_internal_messages.

    The harness sends [system(context), ...internal..., user(prompt)]. Omitting the internal
    block removes Prefix B/C from the byte stream, which is exactly the region the freeze
    protects -- measuring only [system, user] makes both arms identical.
    """
    internal = [e for e in (pairs or []) if isinstance(e, (list, tuple)) and len(e) >= 2]
    if max_exchanges:
        summaries, rest = [], []
        for entry in internal:
            if str(entry[0] or "").startswith("Summaries of earlier messages"):
                summaries.append(entry)
            else:
                rest.append(entry)
        internal = summaries + rest[-max_exchanges:]
    msgs = []
    for entry in internal:
        u = str(entry[0] or "").strip()
        a = str(entry[1] or "").strip()
        if u not in ("", "<|BEGIN-VISIBLE-CHAT|>"):
            msgs.append({"role": "user", "content": u})
        if a:
            msgs.append({"role": "assistant", "content": a})
    return msgs


def load_turn(run_dir: Path, max_exchanges: int) -> tuple[str, list, str]:
    ctx = (run_dir / "context.txt").read_text(encoding="utf-8", errors="replace")
    instr = (run_dir / "instr_prompt.txt").read_text(encoding="utf-8", errors="replace")
    pairs = json.loads((run_dir / "retrieval_payload.json").read_text(encoding="utf-8"))
    return ctx, internal_messages(pairs, max_exchanges), instr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:5007/v1")
    ap.add_argument("--model", default="textgen/gemma-4-26b-a4b")
    # n must be 1. Repeating a prompt makes every call after the first a full prefix-cache
    # hit, so both arms collapse to the same TTFT floor and the mechanism's cost is invisible.
    # The measurement is the SEQUENCE: one first-sighting prompt per turn, interleaved per
    # turn between arms so cache state cannot confound the comparison.
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--params", default=None, help="JSON file with sampling params")
    ap.add_argument("--max-update-history", type=int, default=0,
                    help="max_update_history_exchanges bound the harness passes (0=unlimited)")
    args = ap.parse_args()

    params = None
    if args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))

    arms = {}
    for name, d in (("control", Path(args.control)), ("freeze", Path(args.freeze))):
        turns = sorted(p for p in d.glob("turn_*") if p.is_dir())
        arms[name] = [load_turn(t, args.max_update_history) for t in turns]
        nmsg = len(arms[name][0][1])
        print(f"{name}: {len(arms[name])} turns from {d} | t0 msgs={nmsg} "
              f"ctx={len(arms[name][0][0]) // 1000}K")

    n_turns = min(len(arms["control"]), len(arms["freeze"]))
    results = {k: [] for k in ("control", "freeze")}

    # a warmup call on the first control prompt so the server's first-request cost
    # (a one-time prefix warmup, per the host's calibration) does not land in arm control
    w_ctx, w_int, w_prompt = arms["control"][0]
    try:
        call(args.base, args.model, w_ctx, w_int, w_prompt, params)
        print("warmup done")
    except Exception as e:
        print(f"warmup failed: {e}")

    for i in range(n_turns):
        for arm in ("control", "freeze"):
            ctx, internal, prompt = arms[arm][i]
            samples = []
            for r in range(args.n):
                try:
                    text, finish, ttft, total, usage = call(
                        args.base, args.model, ctx, internal, prompt, params)
                except Exception as e:
                    print(f"  {arm} t{i} r{r}: failed {e}")
                    continue
                samples.append({"ttft": ttft, "total": total,
                                "in": usage.get("prompt_tokens"),
                                "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                "out": len(text), "finish": finish})
            results[arm].append(samples)
            tt = [s["ttft"] for s in samples if s["ttft"] is not None]
            tot = [s["total"] for s in samples]
            if tt and tot:
                print(f"  {arm} t{i}: n={len(tt)} ttft p50={statistics.median(tt):6.2f}s "
                      f"total p50={statistics.median(tot):6.2f}s in={samples[0]['in']} "
                      f"cached={samples[0]['cached']} ctx={len(ctx) // 1000}K")

    print("\n=== summary (interleaved per turn) ===")
    for arm in ("control", "freeze"):
        all_tt = sorted(s["ttft"] for row in results[arm] for s in row if s["ttft"] is not None)
        all_tot = sorted(s["total"] for row in results[arm] for s in row)
        if all_tt:
            print(f"  {arm:<8} ttft  n={len(all_tt):<3} p50={statistics.median(all_tt):6.2f}s "
                  f"mean={statistics.mean(all_tt):6.2f}s floor={all_tt[len(all_tt)//3 - 1]:.2f}s")
        if all_tot:
            print(f"  {arm:<8} total n={len(all_tot):<3} p50={statistics.median(all_tot):6.2f}s "
                  f"mean={statistics.mean(all_tot):6.2f}s floor={all_tot[len(all_tot)//3 - 1]:.2f}s")


if __name__ == "__main__":
    main()