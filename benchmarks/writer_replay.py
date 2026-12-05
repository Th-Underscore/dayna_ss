#!/usr/bin/env python3
"""Writer-prompt replay A/B: re-run one captured writer request under variants.

Replays `fixtures/writer_replay/<name>_writer_request.json` (an oaiproxy capture of a
real writer call: full message array + params) against the local server, N times per
variant, and measures per-reply: named-entity rate (the roster the reply should weave
in), planted-needle hits, reply length, decode time, and reasoning tokens.

Variants differ only in the tail of the final user message and in generation params:
  baseline — the capture as-is
  thinking — enable_thinking=true, reasoning_effort=low (the re-test)
  roster   — a Scene-Focus roster appended after the REMEMBER block
  ideal    — an explicit "your reply must mention X/Y/Z" checklist (upper bound)

Usage (server must already be up; start it via tmp2.sh or the usual strt path):
  python3 writer_replay.py --fixture fixtures/writer_replay/turn021 --n 5 \\
      --variants baseline,thinking,roster,ideal [--out docs/replay_turn021.md]
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

REMEMBER_SENTINEL = "REMEMBER: You are"

ROSTER_BLOCK = """
SCENE FOCUS — the details most relevant to what happens next:\n{roster}\nWeave in what fits the moment. Do not force anything that does not belong."""

IDEAL_BLOCK = """
SPECIFIC DETAILS TO WORK IN (use at least two, naturally):
{checklist}"""


def load_fixture(stem: Path):
    req = json.loads((stem.with_suffix(".json").with_name(stem.name + "_writer_request.json")).read_text())
    manifest = {}
    mpath = stem.with_name(stem.name + "_manifest.json")
    if mpath.is_file():
        manifest = json.loads(mpath.read_text())
    return req, manifest


def read_sse(resp):
    """Accumulate an SSE chat.completions stream into one non-stream-shaped dict."""
    content, reasoning = [], []
    finish = None
    usage = {}
    for raw_line in resp:
        line = raw_line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        for ch in chunk.get("choices", []):
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                reasoning.append(rc)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return {
        "choices": [{"message": {"content": "".join(content),
                                 "reasoning_content": "".join(reasoning)},
                     "finish_reason": finish}],
        "usage": usage,
    }


def call(base: str, model: str, messages, params, timeout=600, thinking_fallback=False):
    # stream exactly as the fixture was captured: this textgen build's non-stream
    # response path 500s after a successful large thinking generation
    body = {"model": model, "messages": messages, "stream": bool(params.get("stream", True))}
    for k in ("temperature", "max_tokens", "top_p", "top_k", "min_p", "repetition_penalty",
              "enable_thinking", "reasoning_effort"):
        if k in params and params[k] is not None:
            body[k] = params[k]
    if body["stream"]:
        body.setdefault("stream_options", {"include_usage": True})
    print(base.rstrip("/") + "/chat/completions")
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            shape = "top-level"
            data = read_sse(r) if body["stream"] else json.loads(r.read())
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", "replace")[:400]
        if not (thinking_fallback and ("enable_thinking" in body or "reasoning_effort" in body)):
            raise RuntimeError(f"HTTP {e.code}: {err}") from None
        print(f"  [thinking] top-level shape rejected ({e.code}); retrying via chat_template_kwargs")
        body.pop("enable_thinking", None)
        body.pop("reasoning_effort", None)
        body["chat_template_kwargs"] = {"enable_thinking": True}
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = read_sse(r) if body["stream"] else json.loads(r.read())
        except urllib.error.HTTPError as e2:
            raise RuntimeError(f"HTTP {e2.code} (chat_template_kwargs): {e2.read().decode('utf-8','replace')[:400]}") from None
        shape = "chat_template_kwargs"
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "content": msg.get("content", ""),
        "reasoning": reasoning,
        "finish": data["choices"][0].get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "dt": dt,
        "shape": shape,
    }


def _needle_terms(entry) -> list[str]:
    if isinstance(entry, dict):
        return [t.lower() for t in entry.get("terms", []) if t]
    return [str(entry).lower()]


def score(reply: str, roster, needles):
    low = reply.lower()
    named = [n for n in roster if n.lower() in low]
    planted = [n for n in needles if any(t in low for t in _needle_terms(n))]
    return {"named": named, "n_named": len(named), "planted": planted, "n_planted": len(planted)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True, help="fixture stem under benchmarks/fixtures/writer_replay/")
    ap.add_argument("--base", default="http://127.0.0.1:5008/v1")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--variants", default="baseline,thinking")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ping", action="store_true", help="one tiny request per variant; prints the full error body")
    args = ap.parse_args()

    stem = Path(args.fixture)
    if not stem.is_absolute():
        stem = Path(__file__).resolve().parent / stem
    req, manifest = load_fixture(stem)
    messages = [dict(m) for m in req["request_messages"]]
    params = dict(req.get("params") or {})
    print(params)

    models = json.loads(urllib.request.urlopen(args.base + "/models", timeout=30).read())
    model = None
    cands = [m["id"] for m in models.get("data", [])]
    for want in (args.model, "user_data/models/", "textgen/gemma-4-26b-a4b", "gemma-4-26b-a4b"):
        if want:
            for cand in cands:
                for want in ("textgen/" + want, want):
                    if want in cand:
                        model = cand
                        break
    if model is None:
        sys.exit(f"model not found on {args.base}: {cands[:8]}")
    print(f"replaying against {args.base} model={model}")

    if args.ping:
        for pv in args.variants.split(","):
            msgs = [{"role": "user", "content": "Say hi in five words."}]
            vp = dict(params)
            if pv == "thinking":
                vp["enable_thinking"] = True
                vp["reasoning_effort"] = "low"
            vp["max_tokens"] = 256
            try:
                r = call(args.base, model, msgs, vp, thinking_fallback=(pv == "thinking"))
                print(f"PING [{pv}] OK shape={r['shape']} ct={r['completion_tokens']} rt={r['reasoning_tokens']} finish={r['finish']}")
                print(f"  content: {r['content'][:120]!r}")
                print(f"  reasoning: {r['reasoning'][:120]!r}")
            except Exception as e:
                print(f"PING [{pv}] FAILED: {e}")
        return

    roster = manifest.get("roster", [])
    needles = manifest.get("needles", [])
    roster_txt = "\n".join(f"- {r}" for r in roster)
    checklist_txt = "\n".join(f"- {r}" for r in needles)

    results = {}
    for variant in args.variants.split(","):
        msgs = [dict(m) for m in messages]
        vparams = dict(params)
        if variant == "thinking":
            vparams["enable_thinking"] = True
            vparams["reasoning_effort"] = "low"
        elif variant == "nodirective":
            # exact-pairing control: the captured request with its generated
            # instruction block removed. The do_instr=true composition differs
            # from do_instr=false in three places, so all three are inverted:
            # the lead-in sentence, the INSTRUCTIONS TO FOLLOW block, and the
            # REMEMBER line's wording (mode 0 adds the POV/tense clause).
            stripped = re.sub(
                r'The following instructions, presented as plain text paragraphs, '
                r'outline how you should construct your response:\n\n'
                r'INSTRUCTIONS TO FOLLOW:\s*"""\n.*?\n"""\n\n'
                r'Adhere loosely to these instructions\.\n',
                "", msgs[-1]["content"], flags=re.S)
            stripped = re.sub(
                r"(Narrate .+? from outside) — and do not repeat or re-speak (.+?)'s lines\.",
                r"\1 — do not repeat or re-speak \2's lines. "
                r"Use the POV and tense specified in the Writing Style directive above.",
                stripped)
            if stripped == msgs[-1]["content"]:
                print(f"  [{variant}] WARNING: strip matched nothing (composition drifted?)")
            msgs[-1]["content"] = stripped
        elif variant == "roster":
            msgs[-1]["content"] += "\n" + ROSTER_BLOCK.format(roster=roster_txt)
        elif variant == "ideal":
            msgs[-1]["content"] += "\n" + IDEAL_BLOCK.format(checklist=checklist_txt)
        rows = []
        for i in range(args.n):
            try:
                r = call(args.base, model, msgs, vparams, thinking_fallback=(variant == "thinking"))
            except Exception as e:
                print(f"  [{variant}] call {i} failed: {e}")
                continue
            s = score(r["content"], roster, needles)
            s.update({"dt": r["dt"], "ct": r["completion_tokens"],
                      "rt": r["reasoning_tokens"], "finish": r["finish"],
                      "words": len(r["content"].split())})
            rows.append(s)
            print(f"  [{variant}] {i+1}/{args.n}: named={s['n_named']} planted={s['n_planted']} "
                  f"ct={s['ct']} rt={s['rt']} {s['dt']:.0f}s finish={s['finish']}")
        if rows:
            results[variant] = rows

    lines = [f"# Writer replay A/B — {stem.name} (model {model}, n={args.n})", ""]
    lines.append("| variant | named/roster | planted/needles | reply words | completion tok | reasoning tok | s/call |")
    lines.append("|---------|--------------|-----------------|-------------|----------------|---------------|--------|")
    for v, rows in results.items():
        nw = sum(r["n_named"] for r in rows) / len(rows)
        np_ = sum(r["n_planted"] for r in rows) / len(rows)
        ct = statistics.mean(r["ct"] or 0 for r in rows)
        rt = statistics.mean(r["rt"] or 0 for r in rows)
        dt = statistics.mean(r["dt"] for r in rows)
        words = statistics.mean(r["words"] for r in rows)
        lines.append(f"| {v} | {nw:.2f} | {np_:.2f} | {words:.0f} | {ct:.0f} | {rt:.0f} | {dt:.0f} |")
    report = "\n".join(lines)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / (out.stem + "_raw.json")).write_text(json.dumps(results, indent=1))
        out.write_text(report, encoding="utf-8")
        print(f"wrote {out} (+ raw json)")
    print(report)


if __name__ == "__main__":
    main()