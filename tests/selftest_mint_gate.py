#!/usr/bin/env python3
"""Hermetic check of the character minting gate.

Two halves, both tested against the production schema and the real filter:
  - the CharacterMap new-entry query prompt carries the stable-designation,
    same-presence dedupe, and descriptive-clause rules (and nothing regressed
    from the earlier sensory-impression/trace/crowd/object exclusions);
  - _normalize_entry_name/article-stripping makes "a silhouette" and
    "the silhouette" dedupe to one entry, and _filter_new_entry_names drops
    the article variant against an existing entry.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# parsing.py uses `from ...utils`, so build the package chain without executing
# the package __init__ files (they pull the whole engine)
import importlib
import types as _types

_ROOT_NAME = "_dss_root"
for _name, _path in (
    (_ROOT_NAME, ROOT),
    (f"{_ROOT_NAME}.agents", ROOT / "agents"),
    (f"{_ROOT_NAME}.agents.data_summarizer", ROOT / "agents" / "data_summarizer"),
):
    if _name not in sys.modules:
        _m = _types.ModuleType(_name)
        _m.__path__ = [str(_path)]
        sys.modules[_name] = _m
_parsing = importlib.import_module(f"{_ROOT_NAME}.agents.data_summarizer.parsing")
_filter_new_entry_names = _parsing._filter_new_entry_names
_normalize_entry_name = _parsing._normalize_entry_name


failures = []

# ---- prompt rules -----------------------------------------------------------
schema = json.loads((ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json").read_text(encoding="utf-8"))
t = schema["definitions"]["CharacterMap"]["defaults"]["new_entry_query_prompt_template"].replace("\\n", " ")

for k in ("MINT ONLY", "NEVER mint a crowd, group, aggregate, or collective",
          "This rule comes first", "ONE stable designation", "same designation",
          "under ANY wording", "Match the presence, not the string",
          "descriptive clause or prose paraphrase", "Never mint a mere sensory impression",
          "the trace or evidence", "crowd or aggregate", "an object (those belong in elements)",
          "NEVER a bare generic noun alone", "must single the person out",
          "A designation that works as a stable identifier is fine",
          "reidentify record renaming the entry"):
    if k not in t:
        failures.append(f"prompt rule missing: {k!r}")

# elements/groups must be untouched this pass (characters-only scope)
for name in ("ElementMap", "GroupMap"):
    e = schema["definitions"][name]["defaults"]["new_entry_query_prompt_template"]
    if "ONE stable designation" in e:
        failures.append(f"{name} unexpectedly carries the characters-only gate")

# noschema must be regenerated to match
nos = json.loads((ROOT / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json").read_text(encoding="utf-8"))
if nos["definitions"]["CharacterMap"]["defaults"]["new_entry_query_prompt_template"] != \
        schema["definitions"]["CharacterMap"]["defaults"]["new_entry_query_prompt_template"]:
    failures.append("noschema out of sync with sceneagg (run scripts/gen_noschema.py)")

# ---- deterministic dedupe ---------------------------------------------------
if _normalize_entry_name("a silhouette") != _normalize_entry_name("the silhouette"):
    failures.append(f"article variants differ: {_normalize_entry_name('a silhouette')!r} vs "
                    f"{_normalize_entry_name('the silhouette')!r}")
if _normalize_entry_name("An old man") != _normalize_entry_name("the old man"):
    failures.append("a/an not stripped: " + str(_normalize_entry_name("An old man")))
if _normalize_entry_name("the examiner") == _normalize_entry_name("examiner") and \
        "examiner" not in _normalize_entry_name("the examiner"):
    failures.append("article strip dropped too much")

existing = {"the silhouette": {"description": "a presence in the dark"}}
kept = _filter_new_entry_names(["a silhouette"], existing)
if kept:
    failures.append(f"article variant survived dedupe: {kept}")
if _filter_new_entry_names(["the Examiner"], existing) != ["the Examiner"]:
    failures.append("unrelated name wrongly dropped")

if failures:
    print("FAILED:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ALL PASSED: minting gate (prompt rules + article-variant dedupe)")