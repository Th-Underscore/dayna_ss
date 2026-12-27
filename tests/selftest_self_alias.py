"""Hermetic checks for the alias guards: no self-alias writes, no stored self-aliases."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from extensions.dayna_ss.agents.data_summarizer.core import DataSummarizer  # noqa: E402
from extensions.dayna_ss.agents.data_summarizer.hygiene import clean_store  # noqa: E402
from extensions.dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from extensions.dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

SCENEAGG = REPO / "user_data/example/schemas/subjects_schema_sceneagg.json"
sp = SchemaParser(str(SCENEAGG), include_descriptions=True)
configure_subject_names(sp)
CHAR = sp.definitions["Character"]
CHARS = sp.definitions["Characters"]

FAILS: list[str] = []


def chk(label, ok, detail=""):
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILS.append(label)


def make_stub():
    stub = DataSummarizer.__new__(DataSummarizer)
    stub.all_subjects_data = {"characters": {"entries": {"Cald": {"aliases": ["Old Ash"]}}}}
    stub._turn_new_entries = {}
    return stub


def validate(branch_name, data, resp, schema):
    return make_stub()._validate_branch_updates(branch_name, data, json.dumps(resp), schema)


entry = {"name": "Cald", "aliases": ["Old Ash"], "status": "present"}

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "aliases.0", "value": "Cald"}], CHAR)
chk("an alias write equal to the entry key is ignored (no error, no retry)",
    not valid and not errors, f"{valid} {errors}")

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "aliases", "value": ["Cald", "Old Ash"]}], CHAR)
chk("a whole alias list carrying the entry key is ignored", not valid and not errors, f"{valid} {errors}")

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "aliases.0", "value": "Cal-d"}], CHAR)
chk("an alias that normalizes to the key is ignored", not valid and not errors, f"{valid} {errors}")

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "aliases.0", "value": "Caldy"}], CHAR)
chk("a genuine alias write still passes", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "status", "value": "Cald"}], CHAR)
chk("a non-alias field may hold the entry name", len(valid) == 1 and not errors, f"{valid} {errors}")

valid, errors = validate("characters.entries.Cald", dict(entry),
                         [{"path": "aliases.0", "value": None}], CHAR)
chk("removing an alias entry is still a removal", len(valid) == 1 and valid[0].get("remove") is True, str(valid))

root_data = {"entries": {"Cald": {"name": "Cald", "aliases": ["Old Ash"]}}}
valid, errors = validate("characters", root_data,
                         [{"path": "entries.Cald.aliases.0", "value": "Cald"}], CHARS)
chk("the root-branch form entries.<slug>.aliases.<idx> is guarded too",
    not valid and not errors, f"{valid} {errors}")

store = {"characters": {"entries": {
    "Cald": {"aliases": ["Cald", "Old Ash"]},
    "Warden Ossic": {"aliases": ["Ossic"]},
    "the Examiner": {"aliases": ["The Examiner", "Examiner"]},
    "the ledger-man": {"aliases": ["the ledger-man", "The Ledger-man"]},
}}}
stats = clean_store(store, summarizer=None, peer_scope=True, log=lambda *_: None)
rows = store["characters"]["entries"]
chk("hygiene drops the self-alias from a stored entry", rows["Cald"]["aliases"] == ["Old Ash"], str(rows["Cald"]))
chk("hygiene keeps a genuine alias", rows["Warden Ossic"]["aliases"] == ["Ossic"], str(rows["Warden Ossic"]))
chk("hygiene drops every self-normalizing spelling",
    rows["the ledger-man"]["aliases"] == [], str(rows["the ledger-man"]))
chk("hygiene counts the dropped aliases",
    stats["self_aliases_removed"] == 5, str(stats))

print(f"\n{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all alias-guard checks passed'}")
sys.exit(1 if FAILS else 0)
