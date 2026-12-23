#!/usr/bin/env python3
"""Replay captured oaiproxy requests against the local model with overridden params.

Fetches request(s) by id from the oaiproxy dashboard API (full request_messages +
params of the original call), applies the parameter overrides, sends them to the
local endpoint through writer_replay.call, and reports per call: finish reason,
completion/reasoning tokens, content and reasoning lengths, whether a <thinking>
block is in content (and closed), and the post-strip prose length.

  python3 benchmarks/replay_request.py --id 2aa7c9d1 2a543e67 --n 2 \
      --enable-thinking --reasoning-effort xhigh --max-tokens 8192

  python3 benchmarks/replay_request.py --ping --max-tokens 256 --enable-thinking \
      --reasoning-effort xhigh          # tiny end-to-end shape check
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXT_ROOT))
sys.path.insert(0, str(EXT_ROOT / "benchmarks"))

from writer_replay import call  # noqa: E402
from utils.text_parsing import strip_thinking  # noqa: E402

DEFAULT_API = "http://localhost:5001/__dashboard/api"
DEFAULT_BASE = "http://127.0.0.1:5007/v1"
DEFAULT_MODEL = "textgen/qwen4-35b-a3b-unbound-nvfp4-fused"

PARAM_KEYS = ("temperature", "max_tokens", "top_p", "top_k", "min_p",
              "repetition_penalty", "enable_thinking", "reasoning_effort")


def fetch_entry(api: str, rid: str) -> dict:
    url = f"{api.rstrip('/')}/requests/{rid}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode())


def build_params(entry: dict, args) -> dict:
    src = entry.get("params") or {}
    params = {k: src[k] for k in PARAM_KEYS if src.get(k) is not None}
    if args.max_tokens is not None:
        params["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        params["temperature"] = args.temperature
    if args.enable_thinking is not None:
        params["enable_thinking"] = args.enable_thinking
    if args.reasoning_effort is not None:
        params["reasoning_effort"] = args.reasoning_effort if args.reasoning_effort != "none" else None
    if args.no_thinking:
        params.pop("reasoning_effort", None)
        params["enable_thinking"] = False
    params["stream"] = True
    return params


def summarize(r: dict) -> dict:
    content = r.get("content") or ""
    reasoning = r.get("reasoning") or ""
    prose = strip_thinking(content)
    has_open = "<think" in content.lower()
    closed = "</think" in content.lower()
    return {
        "finish": r.get("finish"),
        "completion_tokens": r.get("completion_tokens"),
        "reasoning_tokens": r.get("reasoning_tokens"),
        "prompt_tokens": r.get("prompt_tokens"),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "thinking_block_in_content": has_open,
        "thinking_closed": closed,
        "prose_chars": len(prose.strip()),
        "prose_words": len(prose.split()),
        "elapsed_s": round(r.get("dt", 0.0), 1),
        "shape": r.get("shape"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", nargs="*", default=[], help="oaiproxy request id(s) to replay")
    ap.add_argument("--file", nargs="*", default=[], help="saved oaiproxy entry json file(s)")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=1, help="replays per request id")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--reasoning-effort", default=None, help="e.g. low / high / xhigh ('none' drops it)")
    ap.add_argument("--out", default=None, help="write raw per-call results (full content + reasoning) here")
    ap.add_argument("--ping", action="store_true", help="tiny shape check instead of a captured request")
    args = ap.parse_args()

    if args.ping:
        params = build_params({}, args)
        msgs = [{"role": "user", "content": "Say hi in five words."}]
        print(f"PING model={args.model} params={params}")
        try:
            r = call(args.base, args.model, msgs, params, timeout=600,
                     thinking_fallback=bool(params.get("enable_thinking")))
            s = summarize(r)
            print("PING OK", json.dumps(s, sort_keys=True))
            print("  content  :", repr((r.get("content") or "")[:200]))
            print("  reasoning:", repr((r.get("reasoning") or "")[:200]))
        except Exception as e:
            print("PING FAILED:", e)
        return

    entries = []
    for rid in args.id:
        e = fetch_entry(args.api, rid)
        entries.append((rid, e))
    for path in args.file:
        obj = json.loads(Path(path).read_text())
        entries.append((Path(path).stem, obj))
    if not entries:
        sys.exit("no --id or --file given")

    all_results = []
    for label, entry in entries:
        messages = [dict(m) for m in entry.get("request_messages") or []]
        params = build_params(entry, args)
        print(f"=== {label}: {len(messages)} messages, "
              f"chars={sum(len(m.get('content') or '') for m in messages)}, params={params}")
        for i in range(args.n):
            t0 = time.time()
            try:
                r = call(args.base, args.model, messages, params, timeout=1800,
                         thinking_fallback=bool(params.get("enable_thinking")))
            except Exception as e:
                print(f"  [{label} #{i+1}] FAILED: {e}")
                all_results.append({"label": label, "i": i + 1, "error": str(e)})
                continue
            s = summarize(r)
            print(f"  [{label} #{i+1}] {json.dumps(s, sort_keys=True)}")
            print(f"    prose head: {strip_thinking(r.get('content') or '')[:120]!r}")
            all_results.append({"label": label, "i": i + 1, "summary": s,
                                "content": r.get("content"), "reasoning": r.get("reasoning"),
                                "params": params})

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, indent=1))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
