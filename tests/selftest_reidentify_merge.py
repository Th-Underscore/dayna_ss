"""Hermetic checks for reidentify folding a duplicate entry key."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.data_summarizer.reidentify import Reidentify  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


def make_collab(data):
    r = Reidentify.__new__(Reidentify)
    r.turn = type("_Turn", (), {"all_subjects_data": {"characters": data}})()
    r._get_effective_setting = lambda data, cls, key: "aliases"
    return r


# 1. Both names are entries: the duplicate key is folded in and deleted.
data = {
    "the Annex caretaker": {"description": "a", "aliases": [], "importance": {"score": 40}},
    "Orrel Vance": {"description": "b", "aliases": ["the newcomer"], "importance": {"score": 80}},
}
r = make_collab(data)
r._apply_reidentify("characters", data, None, None, [], old_key="the Annex caretaker",
                    canonical="the Annex caretaker", proposed="Orrel Vance")
entry = data.get("the Annex caretaker", {})
check("Orrel Vance" not in data, f"the duplicate key is deleted: {list(data)}")
check(set(entry.get("aliases", [])) == {"Orrel Vance", "the newcomer"},
      f"the loser's name and aliases are unioned in: {entry.get('aliases')}")
check(entry.get("importance", {}).get("score") == 80, f"the higher importance is kept: {entry.get('importance')}")
check(entry.get("description") == "a", "the target keeps its non-empty fields")

# 2. A taken canonical name folds the loser into the existing entry (no numeric variant).
data = {
    "the man beside it": {"description": "tall", "aliases": [], "importance": {"score": 60}},
    "Orrel Vance": {"description": "vance", "aliases": [], "importance": {"score": 30}},
}
r = make_collab(data)
r._apply_reidentify("characters", data, None, None, [], old_key="Orrel Vance",
                    canonical="the man beside it", proposed="the man beside it")
check(list(data) == ["the man beside it"], f"no numeric variant key is minted: {list(data)}")
check("Orrel Vance" in data["the man beside it"].get("aliases", []),
      f"the loser key becomes an alias: {data['the man beside it'].get('aliases')}")
check("the man beside it" not in data["the man beside it"].get("aliases", []),
      "the canonical name is never its own alias")
check(data["the man beside it"].get("description") == "tall", "the canonical keeps its description")

# 3. A fresh name still re-keys the entry in place.
data = {"old_name": {"description": "x", "aliases": [], "importance": {"score": 50}}}
r = make_collab(data)
r._apply_reidentify("characters", data, None, None, [], old_key="old_name",
                    canonical="new_name", proposed="new_name")
check(list(data) == ["new_name"], f"a fresh canonical re-keys the entry: {list(data)}")
check("old_name" in data["new_name"].get("aliases", []), "the old key rotates into the aliases")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
