#!/usr/bin/env python3
"""Audit hard-coded subject / struct / nested-field vocabulary in the engine.

The vocabulary comes from the schema's folded `subjects` map (subject keys plus
each descriptor's container and entry struct names). Categories:

  subjects_attr  SUBJECTS.<name> access where the registry defines no such attribute
  subject_key    string literal equal to a subject key      e.g. "characters"
  struct_name    string literal equal to a declared struct  e.g. "Character"
  nested_field   string literal equal to a nested field name e.g. "who", "now"
  dict_key       ["field"] / ['field'] subscript of the above vocabulary

Usage:
  python3 scripts/audit_hardcoding.py [--detail] [--json] [--category NAME] [path...]

  --detail    print every hit as path:line: source line
  --json      emit JSON ({category: [{file, line, value}]}) instead of the summary
  --category  limit to one category name (repeatable)
  path...     restrict the scan to those files/dirs (default: the engine tree)
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json"

# Nested field names belonging to specific subject structures (not subject or
# struct names themselves). Curated: these are the literal keys the engine used
# to read directly before they were replaced by schema-declared field roles.
NESTED = {
    "who", "now", "start", "end", "entries", "scenes", "chapters", "beats",
    "offscreen", "arcs", "characters", "groups", "elements", "events",
    "knowledge", "current_scene", "general_info", "current_state", "state",
    "_last_state", "_cast", "participants", "knows", "relationships",
    "milestones", "group_status", "owned_by", "held_by",
}

DIRS = ["agents", "rag", "utils", "ui"]
TOP = ["runtime.py", "runtime_tgwui.py", "script.py", "shared.py", "test_direct.py"]

SUBJECTS_ATTR = re.compile(r"\bSUBJECTS\.(\w+)")
STRING_LIT = re.compile(r"""(['"])([A-Za-z_][A-Za-z0-9_]*)\1""")
SUBSCRIPT = re.compile(r"""\[\s*(['"])([A-Za-z_][A-Za-z0-9_]*)\1\s*\]""")


def load_vocabulary() -> tuple[set[str], set[str]]:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    subjects = schema.get("subjects") or {}
    subject_keys = set(subjects)
    struct_names: set[str] = set()
    for spec in subjects.values():
        if isinstance(spec, dict):
            for role in ("struct", "entry"):
                if spec.get(role):
                    struct_names.add(spec[role])
        elif isinstance(spec, str):
            struct_names.add(spec)
    return subject_keys, struct_names


def registry_attrs() -> set[str]:
    """Public attribute names the SubjectRegistry class itself defines."""
    src = (ROOT / "utils" / "subject_names.py").read_text(encoding="utf-8")
    names: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == "SubjectRegistry":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    names.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.add(item.target.id)
    return names


def default_files() -> list[Path]:
    files = []
    for d in DIRS:
        files += sorted((ROOT / d).rglob("*.py"))
    for name in TOP:
        p = ROOT / name
        if p.exists():
            files.append(p)
    return [f for f in files if "__pycache__" not in f.parts]


def collect_files(args: list[str]) -> list[Path]:
    if not args:
        return default_files()
    files: list[Path] = []
    for given in args:
        p = Path(given)
        if p.is_dir():
            files += sorted(p.rglob("*.py"))
        elif p.exists():
            files.append(p)
        else:
            sys.exit(f"path not found: {given}")
    return [f for f in files if "__pycache__" not in f.parts]


def scan(files: list[Path], subject_keys: set[str], struct_names: set[str],
         known_attrs: set[str]) -> dict:
    hits: dict[str, list[tuple[str, int, str, str]]] = {
        "subjects_attr": [], "subject_key": [], "struct_name": [],
        "nested_field": [], "dict_key": [],
    }
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = str(path.resolve().relative_to(ROOT))
        except ValueError:
            rel = str(path)
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            for m in SUBJECTS_ATTR.finditer(line):
                if m.group(1) not in known_attrs:
                    hits["subjects_attr"].append((rel, lineno, m.group(0), line.strip()[:150]))
            seen_vals: set[str] = set()
            for m in STRING_LIT.finditer(line):
                value = m.group(2)
                if value in seen_vals:
                    continue
                seen_vals.add(value)
                if value in subject_keys:
                    hits["subject_key"].append((rel, lineno, value, line.strip()[:150]))
                elif value in struct_names:
                    hits["struct_name"].append((rel, lineno, value, line.strip()[:150]))
                elif value in NESTED:
                    hits["nested_field"].append((rel, lineno, value, line.strip()[:150]))
            for m in SUBSCRIPT.finditer(line):
                value = m.group(2)
                if value in subject_keys or value in struct_names or value in NESTED:
                    hits["dict_key"].append((rel, lineno, value, line.strip()[:150]))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("paths", nargs="*", help="files or dirs to scan (default: the engine tree)")
    ap.add_argument("--detail", action="store_true", help="print every hit as path:line: source")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of the summary")
    ap.add_argument("--category", action="append", default=None,
                    help="limit to a category (repeatable)")
    args = ap.parse_args()

    subject_keys, struct_names = load_vocabulary()
    hits = scan(collect_files(args.paths), subject_keys, struct_names, registry_attrs())
    wanted = set(args.category) if args.category else set(hits)
    unknown = wanted - set(hits)
    if unknown:
        sys.exit(f"unknown category: {', '.join(sorted(unknown))} (have: {', '.join(hits)})")

    if args.json:
        payload = {cat: [{"file": f, "line": ln, "value": v} for f, ln, v, _ in rows]
                   for cat, rows in hits.items() if cat in wanted}
        print(json.dumps(payload, indent=1))
        return

    for cat, rows in hits.items():
        if cat not in wanted:
            continue
        print(f"\n=== {cat}: {len(rows)} hits ===")
        if args.detail:
            for f, ln, v, src in rows:
                print(f"  {f}:{ln}: [{v}] {src}")
            continue
        per_file: dict[str, int] = {}
        for f, _, _, _ in rows:
            per_file[f] = per_file.get(f, 0) + 1
        for f in sorted(per_file, key=lambda x: -per_file[x]):
            print(f"  {f}: {per_file[f]}")


if __name__ == "__main__":
    main()
