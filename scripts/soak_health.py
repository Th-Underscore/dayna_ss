#!/usr/bin/env python3
"""Soak health report for a run: log scan, state trajectory, delta chain,
crystallize coverage, and the standing structural checks.

Mechanical I/O only (no LLM calls). The run directory, its log and its history
chat are resolved from the run itself when not given; subject keys and
structures come from the schema registry, so the report follows the schema
instead of a hard-coded subject list.

Usage:
  python3 scripts/soak_health.py [run] [--log PATH] [--history PATH]
                                 [--sections log,trajectory,delta,crystallize,standing]

  run  a run dir, a path relative to the extension root, or a bare run name
       (default: the most recently modified run with turn_* dirs)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
REPO = HERE.parents[2]
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_paths import resolve_run  # noqa: E402

SCHEMA = EXT / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json"
RUNS_ROOT = EXT / "benchmarks" / "runs"
LOGS_ROOT = RUNS_ROOT / "logs"

LOG_PATTERNS = ["Traceback", "ERROR", "jsonpatch", "Skipped", "Failed to parse",
                "Raw response: YES", "Unexpected field", "1 path(s) failed validation"]


def load_registry():
    from extensions.dayna_ss.utils.schema_parser import SchemaParser
    from extensions.dayna_ss.utils.subject_names import SUBJECTS

    SUBJECTS.configure(SchemaParser(SCHEMA))
    return SUBJECTS


def newest_run() -> Path:
    runs = [p for p in RUNS_ROOT.iterdir() if p.is_dir() and any(p.glob("turn_*"))]
    return max(runs, key=lambda p: p.stat().st_mtime)


def newest_log() -> Path | None:
    logs = sorted(LOGS_ROOT.glob("shounen_twins_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        logs = sorted(LOGS_ROOT.glob("*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def find_history(run: Path) -> Path | None:
    base = run / "sandbox" / "user_data" / "history"
    if not base.exists():
        return None
    chats = [p for p in base.rglob("soak_*") if p.is_dir()]
    return max(chats, key=lambda p: p.stat().st_mtime) if chats else None


def section_log(log_path: Path | None) -> None:
    print("=== log ===")
    if log_path is None or not log_path.exists():
        print("  no log found")
        return
    txt = log_path.read_text(errors="replace")
    print(f"  {log_path.name}: {txt.count(chr(10))} lines")
    for pat in LOG_PATTERNS:
        n = txt.count(pat)
        if n:
            print(f"  {pat!r}: {n}")
    i = txt.find("Traceback")
    if i != -1:
        print("  FIRST TRACEBACK:\n" + txt[max(0, i - 400):i + 1200])


def snapshot_counts(snap: Path, registry) -> dict:
    out: dict = {}
    for desc in registry.all():
        path = snap / f"{desc.key}.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            out[desc.key] = "unreadable"
            continue
        if desc.shape == "entries":
            out[desc.key] = len(data.get("entries") or {}) if isinstance(data, dict) else 0
        elif desc.shape == "archive":
            out[desc.key] = {b: len(data.get(b) or {}) for b in desc.archive_buckets}
        elif desc.shape == "scene":
            num_field = next((k for k in data if k.endswith("_number")), None)
            out[desc.key] = {"number": data.get(num_field) if num_field else None,
                             "who": bool(registry.scene_who(data))}
        else:
            out[desc.key] = f"{len(json.dumps(data))} chars"
    return out


def section_trajectory(run: Path, registry) -> None:
    print("=== trajectory ===")
    turns = sorted(run.glob("turn_*"))
    for t in turns:
        snap = t / "state_snapshot"
        if not snap.exists():
            print(f"  {t.name}: NO snapshot")
            continue
        print(f"  {t.name}: {snapshot_counts(snap, registry)}")


def section_crystallize(run: Path, registry) -> None:
    print("=== crystallize ===")
    turns = sorted(run.glob("turn_*"))
    if not turns:
        print("  no turns")
        return
    snap = turns[-1] / "state_snapshot"
    for desc in registry.all():
        if desc.shape != "entries":
            continue
        path = snap / f"{desc.key}.json"
        if not path.exists():
            continue
        try:
            entries = json.loads(path.read_text()).get("entries") or {}
        except (OSError, ValueError):
            continue
        n = sum(1 for v in entries.values() if isinstance(v, dict) and "_last_state" in v)
        if n:
            print(f"  {desc.key}: _last_state on {n}/{len(entries)} entries in {turns[-1].name}")


def section_delta(run: Path, history: Path | None) -> None:
    print("=== delta chain ===")
    if history is None:
        print("  no history chat under the run sandbox")
        return
    from extensions.dayna_ss.utils.history_delta import _state_files, load_state, read_record

    dirs = sorted([p for p in history.iterdir()
                   if p.is_dir() and p.name != "message_index"],
                  key=lambda p: p.stat().st_mtime)
    recs = [(p, read_record(p)) for p in dirs]
    anchors = [p.name[:8] for p, r in recs if r is None]
    checkpoints = [(p.name[:8], r.get("depth")) for p, r in recs if r and r.get("checkpoint")]
    hybrids = [p.name[:8] for p, r in recs if r and _state_files(p)]
    print(f"  chat={history.name} dirs={len(dirs)} anchors={anchors}")
    print(f"  checkpoints={checkpoints} hybrids={len(hybrids)} {hybrids[:5]}")
    ok = bad = 0
    failures = []
    for p, r in recs:
        if r is None and len(_state_files(p)) < 3:
            continue  # in-progress dir
        try:
            if load_state(p):
                ok += 1
            else:
                bad += 1
                failures.append((p.name[:8], "empty"))
        except Exception as exc:
            bad += 1
            failures.append((p.name[:8], str(exc)[:100]))
    print(f"  load_state ok={ok} bad={bad} {failures[:5]}")


def _archive_buckets(snap: Path, archive) -> dict:
    path = snap / f"{archive.key}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def section_standing(run: Path, log_path: Path | None, registry) -> None:
    print("=== standing ===")
    turns = sorted(run.glob("turn_*"))
    if not turns:
        print("  no turns")
        return
    last = turns[-1]
    snap = last / "state_snapshot"
    archive = registry.archive()

    placeholders, scenes = [], {}
    if archive is not None:
        data = _archive_buckets(snap, archive)
        for bucket in archive.archive_buckets:
            node = data.get(bucket) or {}
            keys = list(node.keys()) if isinstance(node, dict) else []
            placeholders += [(bucket, k) for k in keys
                             if "REPLACE" in k or k.startswith("SCENE #") or k.startswith("CHAPTER #")]
            if bucket == registry.scene_bucket() and isinstance(node, dict):
                scenes = node
    print("  placeholder archive keys:", len(placeholders), placeholders[:5])

    nodes = {k: (registry.range_node(v, "start"), registry.range_node(v, "end"))
             for k, v in scenes.items()}

    def _lead(node: str) -> int | None:
        m = re.match(r"(-?\d+)", str(node or ""))
        return int(m.group(1)) if m else None

    rows = sorted(nodes.items(), key=lambda kv: (_lead(kv[1][0]) is None, _lead(kv[1][0]) or 0))
    broken, prev = [], None
    for k, (st, en) in rows:
        if not st or not en:
            broken.append((k, st, en, "missing node"))
            continue
        start = _lead(st)
        if prev is not None and start is not None and prev + 1 != start:
            broken.append((k, st, en, f"expected node index {prev + 1}"))
        prev = _lead(en) if _lead(en) is not None else prev
    print(f"  scene range chain: {len(rows)} scenes, broken: {broken[:5]}")

    speakers_key = registry.speakers_key()
    speakers = registry.get(speakers_key) if speakers_key else None
    if speakers is not None:
        path = snap / f"{speakers.key}.json"
        names = list(json.loads(path.read_text()).get("entries") or {}) if path.exists() else []
        determiner_led = [n for n in names if re.match(r"^(a |an |the )", n, re.I)]
        subset_pairs = []
        for i, a in enumerate(names):
            ta = set(a.lower().split())
            for b in names[i + 1:]:
                tb = set(b.lower().split())
                if ta < tb or tb < ta:
                    subset_pairs.append((a, b))
        print(f"  roster ({speakers.key}): {len(names)} entries | determiner-led: {determiner_led}")
        print("  subset-name pairs:", subset_pairs[:5])

    def _norm_name(s):
        s = str(s or "").lower().strip()
        for art in ("a ", "an ", "the "):
            if s.startswith(art):
                s = s[len(art):]
                break
        return re.sub(r"[^a-z0-9]", "", s)

    provisional = []
    for td in turns:
        tsnap = td / "state_snapshot"
        try:
            scene = json.loads((tsnap / "current_scene.json").read_text())
        except (OSError, ValueError):
            continue
        who = ((scene or {}).get("now") or {}).get("who") or {}
        for subj, items in who.items():
            if not isinstance(items, list):
                continue
            try:
                data = json.loads((tsnap / f"{subj}.json").read_text())
            except (OSError, ValueError):
                data = {}
            entries = data.get("entries") if isinstance(data, dict) else None
            keys = {_norm_name(k) for k in entries} if isinstance(entries, dict) else set()
            for item in items:
                name = item.get("name") if isinstance(item, dict) else item
                if isinstance(name, str) and name and _norm_name(name) not in keys:
                    provisional.append((td.name, subj, name))
    last_prov = [(s, n) for t, s, n in provisional if t == turns[-1].name]
    print(f"  provisional cast referents (all turns): {len(provisional)} | last turn: {last_prov[:5]}")

    anomalies = []
    for desc in registry.all():
        if desc.shape != "entries":
            continue
        path = snap / f"{desc.key}.json"
        if not path.exists():
            continue
        try:
            entries = (json.loads(path.read_text()).get("entries") or {})
        except (OSError, ValueError):
            continue
        for key, value in entries.items():
            if not isinstance(value, dict):
                anomalies.append((f"{desc.key}.{key}", type(value).__name__))
            elif not value:
                anomalies.append((f"{desc.key}.{key}", "empty"))
    print("  entry anomalies (non-dict / empty):", len(anomalies), anomalies[:5])

    graph = snap / "entity_graph.json"
    if graph.exists():
        try:
            gd = json.loads(graph.read_text())
        except (OSError, ValueError):
            gd = {}
        nodes = gd.get("nodes") or {}
        node_values = nodes.values() if isinstance(nodes, dict) else nodes
        types = Counter(n.get("type") for n in node_values if isinstance(n, dict))
        rels = gd.get("relationships") or []
        fields = Counter((r.get("field_name") or r.get("relation")) for r in rels if isinstance(r, dict))
        print(f"  graph: nodes={len(nodes)} types={dict(types)}")
        print(f"  graph: relationships={len(rels)} fields={dict(fields)}")
    else:
        print("  graph: no entity_graph.json in snapshot")

    if log_path and log_path.exists():
        txt = log_path.read_text(errors="replace")
        full_hits = len(re.findall(r'"(hp|stamina|durability)": "full"', txt))
        print(f"  log: tracebacks={txt.count('Traceback')} 'full' stat values={full_hits}")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("run", nargs="?", default=None,
                    help="run dir, extension-relative path, or bare run name")
    ap.add_argument("--log", default=None, help="run log (default: newest log in benchmarks/runs/logs)")
    ap.add_argument("--history", default=None, help="history chat dir (default: newest soak_* under the run sandbox)")
    ap.add_argument("--sections", default="log,trajectory,delta,crystallize,standing",
                    help="comma-separated: log,trajectory,delta,crystallize,standing")
    args = ap.parse_args()

    registry = load_registry()
    run = resolve_run(args.run) if args.run else newest_run()
    if not run.exists():
        sys.exit(f"run not found: {run}")
    log_path = Path(args.log) if args.log else newest_log()
    history = (Path(args.history) if args.history
               else (find_history(run) if "delta" in args.sections else None))

    print("RUN:", run)
    print("LOG:", log_path)
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    if "log" in sections:
        section_log(log_path)
    if "trajectory" in sections:
        section_trajectory(run, registry)
    if "crystallize" in sections:
        section_crystallize(run, registry)
    if "delta" in sections:
        section_delta(run, history)
    if "standing" in sections:
        section_standing(run, log_path, registry)


if __name__ == "__main__":
    main()
