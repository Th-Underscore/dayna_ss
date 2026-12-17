"""Layer 5: a null that addresses a whole dataclass entry is a dead slot, not an absent value.

Measured on s122: the LLM emits {"path": "goals.pass_the_ashen_gate", "value": null} -- a null
for an entire Goal entry, mixing the not-applicable convention it uses for FIELDS ("hiding":
null) into the entry slot. recursive_set writes that null, both write paths then refuse a None
parent, so every later per-field write is skipped and the literal None reaches the writer's
context. Kira's goals ended 4-of-7 null with 176 skipped field writes.

Null stays legal for a field, for a plain scalar field, and for a container of scalars.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
CHAR = sp.definitions["Character"]
ds = DataSummarizer.__new__(DataSummarizer)

# an existing entry so the path resolves without Layer 3 rejecting the key
DATA = {"entries": {"Kira Hakari": {
    "goals": {"drill_kindling_fist": {"want": "x", "hiding": None}},
    "traits": {"grit": "keeps going"},
    "relationships": {"Soren Hakari": {"relation": "twin"}},
}}}

FAILS = []


def run(path, value):
    resp = json.dumps([{"path": path, "value": value}])
    return ds._validate_branch_updates("characters.entries", DATA, resp, schema_class=CHAR)


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


# --- rejected: null where an entry (or the entry map) is the target -----------------------
for path in ("goals.pass_the_ashen_gate", "goals.light_the_hearth_lamp", "goals.swear_annex_oath"):
    valid, errors = run(path, None)
    chk(f"null for entry '{path}' rejected with feedback",
        not valid and any("null is not a valid value for an entry" in e for e in errors),
        f"valid={valid} errs={errors}")

valid, errors = run("goals", None)
chk("null for the whole dict-of-dataclass container rejected",
    not valid and any("null is not a valid value for an entry" in e for e in errors),
    f"valid={valid} errs={errors}")

# the retry path feeds the error back, so the message must name the offending path
valid, errors = run("goals.enter_the_ember_annex", None)
chk("the error names the path so retry feedback is actionable",
    any("goals.enter_the_ember_annex" in e for e in errors), str(errors))

# --- allowed: null where a FIELD or a scalar container is the target ----------------------
for label, path in (
    ("a null field inside an entry (Goal.hiding-style not-applicable)", "goals.drill_kindling_fist.hiding"),
    ("a whole field of the entry", "goals.drill_kindling_fist.want"),
    ("a plain str field on the character", "status"),
    ("a keyed scalar container", "traits"),
):
    valid, errors = run(path, None)
    chk(f"{label} stays legal", bool(valid) and not errors, f"valid={valid} errs={errors}")

# --- allowed: real values are untouched --------------------------------------------------
for label, path, value in (
    ("a real object for a whole entry", "goals.pass_the_ashen_gate", {"want": "y", "hiding": None}),
    ("a real scalar field", "goals.drill_kindling_fist.horizon", "scene"),
    ("a real string field", "status", "at the ring"),
    ("a real keyed container", "traits", {"grit": "keeps going"}),
):
    valid, errors = run(path, value)
    chk(f"{label} accepted", bool(valid) and not errors, f"valid={valid} errs={errors}")

# --- the same shape on the other two dict-of-dataclass branches ---------------------------
for label, path in (
    ("a null participant edge", "relationships.Soren Hakari"),
    ("a null relationship field", "relationships.Soren Hakari.relation"),
):
    valid, errors = run(path, None)
    expect_reject = label.startswith("a null participant")
    ok = (not valid) if expect_reject else bool(valid)
    chk(f"{label} {'rejected' if expect_reject else 'allowed'}", ok, f"valid={valid} errs={errors}")

# --- helper-level regression --------------------------------------------------------------
chk("helper: goads-style entry path is an entry", ds._path_targets_entry(["goals", "x"], CHAR))
chk("helper: the entry map itself is an entry", ds._path_targets_entry(["goals"], CHAR))
chk("helper: a field inside an entry is not", not ds._path_targets_entry(["goals", "x", "hiding"], CHAR))
chk("helper: a top-level field is not", not ds._path_targets_entry(["status"], CHAR))
chk("helper: no schema class is not", not ds._path_targets_entry(["goals", "x"], None))

print(f"\n{len([f for f in FAILS])} failures" if FAILS else "\nALL GREEN")
sys.exit(1 if FAILS else 0)
