#!/usr/bin/env python3
"""A/B the branch-update path/value format against RFC 6902 JSON Patch.

Fetches captured branch-update prompts from the oaiproxy dashboard API, replays
each against the local model twice — arm A with the prompt as captured, arm B
with the same prompt's format block rewritten to RFC 6902 — and reports, per
arm: parse rate, shape rate, entry-scope violations, and delete style (a
`remove` op in B vs a null value in A).

  python3 benchmarks/jsonpatch_ab.py --ids 358109e6 4db15dd4 --n 1
  python3 benchmarks/jsonpatch_ab.py --pick 8 --out /tmp/jsonpatch_ab.json
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXT_ROOT))
sys.path.insert(0, str(EXT_ROOT / "benchmarks"))

from writer_replay import call  # noqa: E402
from utils.text_parsing import strip_thinking  # noqa: E402

DEFAULT_API = "http://localhost:5001/__dashboard/api"
DEFAULT_BASE = "http://127.0.0.1:5007/v1"
DEFAULT_MODEL = "textgen/qwen4-35b-a3b-unbound"

PATH_SCOPE_B = (
    "PATH SCOPE — All paths you emit are JSON Pointers (RFC 6901) RELATIVE to the entry "
    "identified below: they start with '/' and segments are separated by '/'. Do NOT include "
    "the branch path (e.g., 'characters.Dex', 'events.scenes', 'general_info') or an entry-key "
    "prefix as a path prefix. The first segment of your path is the FIELD within the entry "
    "(e.g., '/status', '/traits/0', '/relationships/Bob/0/status' — not '/Dex/status')."
)
PATH_TYPES_B = (
    "PATH TYPES — Check the Relevant Schema for each field's type before emitting a path. "
    "Scalar fields (str, int) use the field name as the full path (e.g., '/writing_style', not "
    "'/writing_style/0'). List fields use numeric indices (e.g., '/traits/0'). Dict fields use "
    "the key name (e.g., '/relationships/Dex/status')."
)
DELETE_A = re.compile(r"\(emit a change setting the key's value to null\)")
DELETE_B = (
    '(emit an RFC 6902 remove op, e.g. {"op": "remove", "path": "/current_state/conditions/<key>"})'
)


def fetch(api: str, rid: str) -> dict:
    with urllib.request.urlopen(f"{api.rstrip('/')}/requests/{rid}", timeout=60) as r:
        return json.loads(r.read().decode())


def user_text(messages: list) -> str:
    return "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")


def rewrite_to_jsonpatch(user: str) -> tuple[str, list[str]]:
    """Rewrite the prompt's format block to RFC 6902; returns (text, change notes)."""
    notes = []
    out, n = re.subn(r"^PATH SCOPE — .*$", PATH_SCOPE_B, user, flags=re.M)
    notes.append(f"path_scope={n}")
    out, n = re.subn(r"^PATH TYPES — .*$", PATH_TYPES_B, out, flags=re.M)
    notes.append(f"path_types={n}")
    out, n = DELETE_A.subn(DELETE_B, out)
    notes.append(f"delete={n}")

    m = re.search(
        r"(Example of expected output if updates are needed:\n)(\[.*?\n\])",
        out, flags=re.S,
    )
    if not m:
        notes.append("example=MISSING")
        return out, notes
    try:
        items = json.loads(m.group(2))
    except Exception as exc:  # noqa: BLE001 - report, do not fail the A/B
        notes.append(f"example=UNPARSEABLE({exc})")
        return out, notes
    ops = []
    for item in items:
        if not isinstance(item, dict) or "path" not in item:
            continue
        pointer = "/" + str(item["path"]).replace(".", "/")
        if "value" in item:
            ops.append({"op": "replace", "path": pointer, "value": item["value"]})
    ops.append({"op": "remove", "path": "/traits/old_key"})
    body = "[\n" + ",\n".join("  " + json.dumps(o, ensure_ascii=False) for o in ops) + "\n]"
    out = out[: m.start(2)] + body + out[m.end(2):]
    notes.append(f"example_ops={len(ops)}")
    return out, notes


def arm_b_messages(messages: list) -> tuple[list, list[str]]:
    out, notes = [], []
    for msg in messages:
        if msg.get("role") == "user":
            text, notes = rewrite_to_jsonpatch(msg.get("content", ""))
            out.append({**msg, "content": text})
        else:
            out.append(dict(msg))
    return out, notes


BRANCH_PREFIXES = ("characters", "groups", "elements", "events", "arcs",
                   "knowledge", "general_info", "current_scene")


def _strip_fences(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*$", "", text, flags=re.M)
    text = re.sub(r"^```\s*$", "", text, flags=re.M)
    return text.strip()


def _first_segment(path: str) -> str:
    return re.split(r"[./]", str(path).lstrip("/"), maxsplit=1)[0]


def parse_response(content: str, arm: str) -> dict:
    text = _strip_fences(strip_thinking(content or "").strip())
    res = {"arm": arm, "chars": len(text), "no_updates": False, "json_ok": False,
           "shape_ok": False, "n_ops": 0, "scope_violations": 0, "removes": 0,
           "null_values": 0, "error": ""}
    if text.strip("\"'").strip() == "NO_UPDATES_REQUIRED":
        res["no_updates"] = True
        return res
    try:
        data = json.loads(text)
    except Exception as exc:  # noqa: BLE001 - the parse failure is the measurement
        res["error"] = f"json: {exc}"
        return res
    res["json_ok"] = True
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        res["error"] = "not a list"
        return res
    bad = 0
    for item in data:
        if not isinstance(item, dict) or "path" not in item:
            bad += 1
            continue
        if arm == "A":
            if "value" not in item:
                bad += 1
                continue
            if item["value"] is None:
                res["null_values"] += 1
        else:
            if item.get("op") not in ("add", "replace", "remove", "test"):
                bad += 1
                continue
            if item["op"] != "remove" and "value" not in item:
                bad += 1
                continue
            if item["op"] == "remove":
                res["removes"] += 1
            if "value" in item and item["value"] is None:
                res["null_values"] += 1
        if _first_segment(item["path"]) in BRANCH_PREFIXES:
            res["scope_violations"] += 1
    res["n_ops"] = len(data)
    res["shape_ok"] = bad == 0 and len(data) > 0
    if bad:
        res["error"] = f"{bad} malformed op(s)"
    return res


PARAM_KEYS = ("temperature", "max_tokens", "top_p", "top_k", "min_p",
              "repetition_penalty", "enable_thinking", "reasoning_effort")


def load_prompt(api: str, rid: str) -> tuple[list, dict]:
    entry = fetch(api, rid)
    messages = entry.get("request_messages") or []
    params = {k: v for k, v in (entry.get("params") or {}).items() if k in PARAM_KEYS and v is not None}
    params["stream"] = True
    return messages, params


def summarize(rows: list[dict]) -> None:
    for arm in ("A", "B"):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        n = len(sub)
        print(f"\n== arm {arm}: n={n}")
        print(f"   no_updates      : {sum(r['no_updates'] for r in sub)}")
        print(f"   json_ok         : {sum(r['json_ok'] for r in sub)}")
        print(f"   shape_ok        : {sum(r['shape_ok'] for r in sub)}")
        print(f"   scope_violations: {sum(r['scope_violations'] for r in sub)}")
        print(f"   remove/null ops : {sum(r['removes'] for r in sub)} / {sum(r['null_values'] for r in sub)}")
        print(f"   avg ops         : {round(sum(r['n_ops'] for r in sub) / n, 2)}")
        print(f"   errors          : {[r['error'][:50] for r in sub if r['error']][:5]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", nargs="*", default=[], help="oaiproxy request ids")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=1, help="samples per arm per prompt")
    ap.add_argument("--out", default="", help="write raw rows as JSON")
    args = ap.parse_args()
    if not args.ids:
        ap.error("--ids is required")

    rows = []
    for rid in args.ids:
        messages, params = load_prompt(args.api, rid)
        b_messages, notes = arm_b_messages(messages)
        print(f"\n### {rid} prompt_chars={len(user_text(messages))} rewrite={notes}")
        for arm, msgs in (("A", messages), ("B", b_messages)):
            for i in range(args.n):
                r = call(args.base, args.model, msgs, params)
                content = r.get("content") or ""
                res = parse_response(content, arm)
                res.update({"id": rid, "sample": i, "finish": r.get("finish"),
                            "completion_tokens": r.get("completion_tokens"),
                            "dt": round(r.get("dt", 0.0), 1), "raw": content[:20000]})
                rows.append(res)
                print(f"  {arm}#{i} finish={res['finish']} tok={res['completion_tokens']} "
                      f"json={res['json_ok']} shape={res['shape_ok']} ops={res['n_ops']} "
                      f"rm={res['removes']} null={res['null_values']} "
                      f"scope_viol={res['scope_violations']} err={res['error'][:60]}")
    summarize(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
