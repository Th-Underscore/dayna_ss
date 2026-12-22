"""Hermetic checks that trigger prompt-template overrides resolve to the right role.

`query_branch_for_changes` derives its query template from the update template
name (`*_update_prompt_template` → `*_query_prompt_template`). A query template
(a YES/NO gate question) passed as `prompt_template` therefore becomes the
update prompt, which the update parser can never parse.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

checks: list[tuple[bool, str]] = []
notes: list[str] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json"
GATE_RE = re.compile(r"respond with only ['\"]?(YES|NO)", re.I)


def resolve_template(cls, key: str, cfg: dict):
    """Mirror _get_effective_setting's template lookup for trigger overrides."""
    if cfg and key in cfg:
        return cfg[key]
    value = getattr(cls, key, None)
    if value is not None:
        return value
    return (cls.defaults or {}).get(key)


parser = SchemaParser(SCHEMA)
seen = 0
gates = 0
selects = 0
for name, cls in parser.definitions.items():
    for trigger, entries in (cls.trigger_map or {}).items():
        for index, (action, config) in enumerate(entries or []):
            action_name = getattr(action, "name", str(action))
            if action_name == "PERFORM_GATE_CHECK":
                gates += 1
                gate_tpl = resolve_template(cls, "gate_check_prompt_template", config or {})
                check(
                    bool(gate_tpl) and bool(GATE_RE.search(gate_tpl or "")),
                    f"{name}.{trigger}[{index}]: gate_check_prompt_template resolves to a YES/NO gate",
                )
                continue
            if action_name == "SELECT_ENTRIES_TO_UPDATE":
                cfg = config or {}
                sel_key = cfg.get("prompt_template") or "select_entries_to_update_prompt_template"
                sel_tpl = resolve_template(cls, sel_key, cfg)
                selects += 1
                check(
                    bool(sel_tpl) and "JSON array" in (sel_tpl or ""),
                    f"{name}.{trigger}[{index}]: select template {sel_key!r} resolves to a JSON-array prompt",
                )
                continue
            if action_name != "QUERY_BRANCH_FOR_CHANGES":
                continue
            cfg = config or {}
            update_key = cfg.get("prompt_template", "branch_update_prompt_template")
            if "_update" in update_key:
                query_key = update_key.replace("_update", "_query")
            else:
                query_key = "branch_query_prompt_template"
            update_tpl = resolve_template(cls, update_key, cfg)
            query_tpl = resolve_template(cls, query_key, cfg)
            seen += 1
            check(
                not (update_tpl and GATE_RE.search(update_tpl)),
                f"{name}.{trigger}[{index}]: update template {update_key!r} is not a YES/NO gate",
            )
            if not cfg.get("skip_query") and query_tpl:
                check(
                    bool(GATE_RE.search(query_tpl)),
                    f"{name}.{trigger}[{index}]: query template {query_key!r} resolves to a YES/NO gate",
                )
            if not update_tpl or (not cfg.get("skip_query") and not query_tpl):
                notes.append(f"{name}.{trigger}[{index}]: missing template(s) — upd={update_key} q={query_key}")

check(seen > 0, "the shipped schema declares query_branch_for_changes triggers")
check(gates > 0, "the shipped schema declares perform_gate_check triggers")
check(selects > 0, "the shipped schema declares select_entries_to_update triggers")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
for note in notes:
    print(f"NOTE {note}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
