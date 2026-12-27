"""Every worked path example in the branch-update prompts must resolve against its own class.

s164: the prose taught `traits.0` / `traits.-` as the list form, but `traits` is
`dict[str, str]` in both classes that declare it -- the prompt's only worked example of
the `-` append token was a map field, and the model transferred it to `events.-`,
`learned.-`, `setpieces.-` and `relationships.-` (20 referent rejections, 5 dropped
branches). These checks keep the static examples honest.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
NOSCHEMA = REPO / "user_data/example/schemas/subjects_schema_noschema.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def _alias(t):
    for _ in range(8):
        if getattr(t, "definition_type", None) != "alias":
            return t
        inner = getattr(t, "_field", None)
        if inner is None:
            return None
        t = inner.type
    return t


def _resolves(cls, keys) -> bool:
    """True when `keys` walks the schema from `cls` (field names, map keys, list indices)."""
    node = _alias(cls)
    for k in keys:
        if node is None:
            return False
        origin = getattr(node, "__origin__", None)
        if origin in (dict, list):
            node = _alias(getattr(node, "__args__", (None,))[-1])
            continue
        fields = getattr(node, "_fields", None)
        if isinstance(fields, dict) and k in fields:
            node = _alias(fields[k].type)
            continue
        return False
    return True


def _templates(definitions):
    for cname, d in definitions.items():
        tpl = (getattr(d, "defaults", None) or {}).get("branch_update_prompt_template")
        if tpl:
            yield cname, tpl


def _example_paths(tpl):
    i = tpl.find("Example of expected output")
    if i < 0:
        return []
    m = re.search(r"\[\s*\n(.*?)\n\]", tpl[i:i + 700], re.S)
    if not m:
        return []
    return re.findall(r'\{"path":\s*"([^"]+)"', m.group(1))


# --- every expected-output example path resolves against its class --------------------------
bad: list[tuple[str, str]] = []
checked = 0
for cname, tpl in _templates(sp.definitions):
    for path in _example_paths(tpl):
        checked += 1
        keys = path.split(".")
        if _resolves(sp.definitions[cname], keys):
            continue
        # an entry-level template may prefix the example with the entry key
        if len(keys) > 1 and _resolves(sp.definitions[cname], keys[1:]):
            continue
        bad.append((cname, path))
chk(f"every expected-output example path resolves against its class ({checked} paths)",
    not bad, str(bad))

# --- no template teaches a map field as a list ----------------------------------------------
MAP_LIST = ("traits.0", "traits.-", "relationships.0", "events.0", "knows.0", "learned.0")
offenders = [
    (cname, needle)
    for cname, tpl in _templates(sp.definitions)
    for needle in MAP_LIST
    if needle in tpl
]
chk("no template names a map field as a list or append target", not offenders, str(offenders))

# --- the map rule is stated -----------------------------------------------------------------
missing_rule = [
    cname for cname, tpl in _templates(sp.definitions)
    if "PATH TYPES" in tpl and "NEVER '-'" not in tpl
]
chk("every template with PATH TYPES states that a map key is never '-'",
    not missing_rule, str(missing_rule))

# --- the generated noschema copy carries the same prose -------------------------------------
nos = json.loads(NOSCHEMA.read_text(encoding="utf-8"))
nos_bad = [
    cname for cname, tpl in _templates(nos["definitions"])
    for needle in MAP_LIST if needle in tpl
]
chk("the noschema templates carry the same correction", not nos_bad, str(nos_bad))

print(f"\n{len(FAILS)} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
