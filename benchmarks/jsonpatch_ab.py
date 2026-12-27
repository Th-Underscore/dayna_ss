#!/usr/bin/env python3
"""A/B the branch-update path/value format against RFC 6902 JSON Patch.

Fetches captured branch-update prompts from the oaiproxy dashboard API, replays
each against the local model twice — arm A with the prompt as captured, arm B
with the same prompt's format block rewritten to RFC 6902 — and reports, per
arm: parse rate, shape rate, entry-scope violations, op mix and list-index
behaviour (a `-` append in B vs an out-of-range index in A).

  python3 benchmarks/jsonpatch_ab.py --ids 358109e6 4db15dd4 --n 1
  python3 benchmarks/jsonpatch_ab.py --pick 8 --since 2026-12-26T10:00:00 --out /tmp/jsonpatch_ab.json
  python3 benchmarks/jsonpatch_ab.py --guard-hits benchmarks/runs/logs/shounen_twins_qwen4unbound_s163.log
"""
import argparse
import datetime
import json
import jsonc
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

EXT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXT_ROOT))
sys.path.insert(0, str(EXT_ROOT / "benchmarks"))

from writer_replay import call  # noqa: E402
from utils.helpers import split_keys_to_list  # noqa: E402
from utils.text_parsing import strip_thinking  # noqa: E402

DEFAULT_API = "http://localhost:5001/__dashboard/api"
DEFAULT_BASE = "http://127.0.0.1:5007/v1"
DEFAULT_MODEL = "textgen/qwen4-35b-a3b-unbound"

PROMPT_QUERY = "Respond ONLY with the JSON list of updates"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
GUARD_LINE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{3})\]\s+path '(?P<path>[^']+)': "
    r"(?P<why>index \d+ is out of range|index \d+ does not name an existing entry|negative index)"
)

OPS_B = (
    'OPS — Each change is one RFC 6902 operation: {"op": "add", "path": ..., "value": ...} '
    'creates a new key or entry; {"op": "replace", "path": ..., "value": ...} updates an '
    'existing value; {"op": "remove", "path": ...} deletes an entry; '
    '{"op": "move", "from": ..., "path": ...} renames an entry and '
    '{"op": "copy", "from": ..., "path": ...} duplicates one.'
)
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
    "'/writing_style/0'). List fields use numeric indices (e.g., '/traits/0'), or '-' as the "
    "final segment to append to a list (e.g., '/traits/-'). Dict fields use the key name "
    "(e.g., '/relationships/Dex/status')."
)
DELETE_A = re.compile(r"\(emit a change setting the key's value to null\)")
DELETE_B = '(emit an RFC 6902 remove op, e.g. {"op": "remove", "path": "/current_state/conditions/<key>"})'
PRUNING_A = re.compile(
    r"Emit the entry's path with a null value \(`\{\"path\": \"[^\"]+\", \"value\": null\}`\) — it removes the entry"
)
PRUNING_B = 'Emit an RFC 6902 remove op (`{"op": "remove", "path": "/<entry path>"}`) — it removes the entry'
KNOWLEDGE_A = re.compile(r"\(`\{\"path\": \"entries\.<slug>\", \"value\": null\}` is ignored\)")
KNOWLEDGE_B = '(`{"op": "remove", "path": "/entries/<slug>"}` is ignored)'


def fetch(api: str, rid: str) -> dict:
    with urllib.request.urlopen(f"{api.rstrip('/')}/requests/{rid}", timeout=60) as r:
        return json.loads(r.read().decode())


def api_get(api: str, path: str, params: dict) -> dict:
    qs = urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")})
    with urllib.request.urlopen(f"{api.rstrip('/')}/{path}?{qs}", timeout=120) as r:
        return json.loads(r.read().decode())


def user_text(messages: list) -> str:
    return "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")


def _pointer(keys: list[str]) -> str:
    return "/" + "/".join(str(k).replace("~", "~0").replace("/", "~1") for k in keys)


def _state_block(text: str) -> dict | None:
    """The prompt's current-state JSON object (last fenced block that parses to a dict)."""
    found = None
    for m in re.finditer(r"```json\n(.*?)\n```", text, flags=re.S):
        try:
            data = jsonc.loads(m.group(1))
        except Exception:  # noqa: BLE001 - not the state block
            continue
        if isinstance(data, dict):
            found = data
    return found


def _path_exists(state: dict | None, keys: list[str]) -> bool:
    node = state
    for k in keys:
        if isinstance(node, dict) and k in node:
            node = node[k]
        elif isinstance(node, list) and str(k).isdigit() and int(k) < len(node):
            node = node[int(k)]
        else:
            return False
    return True


def rewrite_to_jsonpatch(user: str) -> tuple[str, list[str]]:
    """Rewrite the prompt's format block to RFC 6902; returns (text, change notes)."""
    notes = []
    state = _state_block(user)
    out, n = re.subn(r"^The path should be a dot-separated str[^\n]*$", OPS_B, user, flags=re.M)
    notes.append(f"path_desc={n}")
    out, n = re.subn(r"^PATH SCOPE — .*$", PATH_SCOPE_B, out, flags=re.M)
    notes.append(f"path_scope={n}")
    out, n = re.subn(r"^PATH TYPES — .*$", PATH_TYPES_B, out, flags=re.M)
    notes.append(f"path_types={n}")
    out, n = DELETE_A.subn(DELETE_B, out)
    notes.append(f"delete={n}")
    out, n = PRUNING_A.subn(PRUNING_B, out)
    notes.append(f"pruning={n}")
    out, n = KNOWLEDGE_A.subn(KNOWLEDGE_B, out)
    notes.append(f"knowledge={n}")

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
    has_remove = False
    for item in items:
        if not isinstance(item, dict) or "path" not in item:
            continue
        keys = split_keys_to_list(str(item["path"]))
        pointer = _pointer(keys)
        if "value" not in item or item["value"] is None:
            ops.append({"op": "remove", "path": pointer})
            has_remove = True
            continue
        # add on an array index inserts, so an indexed example stays a replace;
        # add is only used for a key the current state does not carry.
        op = "replace" if state is None or str(keys[-1]).isdigit() or _path_exists(state, keys) else "add"
        ops.append({"op": op, "path": pointer, "value": item["value"]})
    if not has_remove:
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
           "null_values": 0, "appends": 0, "moves": 0, "copies": 0,
           "error": ""}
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
            if item.get("op") not in ("add", "replace", "remove", "move", "copy"):
                bad += 1
                continue
            if item["op"] in ("move", "copy") and "from" not in item:
                bad += 1
                continue
            if item["op"] not in ("remove", "move", "copy") and "value" not in item:
                bad += 1
                continue
            if item["op"] == "remove":
                res["removes"] += 1
            if item["op"] == "move":
                res["moves"] += 1
            if item["op"] == "copy":
                res["copies"] += 1
            if "value" in item and item["value"] is None:
                res["null_values"] += 1
        if str(item["path"]).rstrip("/").endswith("/-") or str(item["path"]).endswith(".-"):
            res["appends"] += 1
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


def pick_prompts(api: str, n: int, since: str, until: str) -> list[str]:
    """Ids of captured branch-update prompts in the window, spread across it."""
    rows = api_get(api, "requests", {
        "q_in": f'"{PROMPT_QUERY}"', "since": since, "until": until,
        "order": "asc", "limit": 5000, "fields": "id,time",
    }).get("items") or []
    if not rows:
        return []
    if len(rows) <= n:
        return [r["id"] for r in rows]
    step = len(rows) / n
    return [rows[int(i * step)]["id"] for i in range(n)]


def guard_hit_ids(api: str, log_path: str, date: str) -> list[str]:
    """Ids of the requests whose response tripped a list-index guard in the run log."""
    times: list[tuple[str, str]] = []
    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = GUARD_LINE.match(ANSI.sub("", line))
        if m:
            times.append((m.group("ts"), m.group("path")))
    ids: list[str] = []
    seen: set[str] = set()
    for ts, path in times:
        hh, mm, rest = ts.split(":")
        sec = float(rest)
        start = datetime.datetime.fromisoformat(f"{date}T{hh}:{mm}:00") + datetime.timedelta(seconds=sec - 60)
        end = start + datetime.timedelta(seconds=120)
        rows = api_get(api, "requests", {
            "q_out": f'"{path}"', "since": start.isoformat(sep=" "),
            "until": end.isoformat(sep=" "), "limit": 20, "fields": "id,time",
        }).get("items") or []
        if not rows:
            print(f"  guard {ts} {path} -> NO MATCH")
            continue
        target = datetime.datetime.fromisoformat(f"{date}T{hh}:{mm}:{rest}")
        rows.sort(key=lambda r: abs((datetime.datetime.fromisoformat(r["time"]) - target).total_seconds()))
        rid = rows[0]["id"]
        if rid in seen:
            print(f"  guard {ts} {path} -> {rid} (same request)")
            continue
        seen.add(rid)
        ids.append(rid)
        print(f"  guard {ts} {path} -> {rid} ({rows[0]['time']})")
    return ids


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
        print(f"   '-' appends     : {sum(r['appends'] for r in sub)}")
        print(f"   move/copy ops   : {sum(r['moves'] for r in sub)} / {sum(r['copies'] for r in sub)}")
        print(f"   avg ops         : {round(sum(r['n_ops'] for r in sub) / n, 2)}")
        print(f"   errors          : {[r['error'][:50] for r in sub if r['error']][:5]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", nargs="*", default=[], help="oaiproxy request ids")
    ap.add_argument("--pick", type=int, default=0, help="pick N captured branch-update prompts")
    ap.add_argument("--since", default="", help="window start for --pick (ISO datetime)")
    ap.add_argument("--until", default="", help="window end for --pick (ISO datetime)")
    ap.add_argument("--guard-hits", default="", help="soak log: select the prompts that tripped a list-index guard")
    ap.add_argument("--date", default="", help="log date for --guard-hits (YYYY-MM-DD, default: log mtime)")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=1, help="samples per arm per prompt")
    ap.add_argument("--out", default="", help="write raw rows as JSON")
    args = ap.parse_args()
    ids = list(args.ids)
    if args.pick:
        ids += pick_prompts(args.api, args.pick, args.since, args.until)
    if args.guard_hits:
        date = args.date or datetime.datetime.fromtimestamp(
            Path(args.guard_hits).stat().st_mtime).strftime("%Y-%m-%d")
        ids += guard_hit_ids(args.api, args.guard_hits, date)
    if not ids:
        ap.error("--ids, --pick or --guard-hits is required")

    rows = []
    for rid in ids:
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
                      f"rm={res['removes']} null={res['null_values']} app={res['appends']} "
                      f"mv/cp={res['moves']}/{res['copies']} "
                      f"scope_viol={res['scope_violations']} err={res['error'][:60]}")
    summarize(rows)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
