"""Hermetic checks for the crystallize scene->entity carry mechanism.

Covers: (1) the schema declares the crystallize dict-action on each Scene*
struct under on_new_scene with from/target; (2) Character/Group/Element carry
the underscore-private _last_state target; (3) the engine's
_crystallize_scene_state promotes a cast entry's state onto the entity.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.schema_parser import SchemaParser, Trigger, Action  # noqa: E402

SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json"
checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


sp = SchemaParser(str(SCHEMA))

# (1) crystallize declared on each Scene* struct under on_new_scene
for scene_name, subj in (("SceneCharacter", "characters"), ("SceneGroup", "groups"), ("SceneElement", "elements")):
    cls = sp.definitions.get(scene_name)
    check(cls is not None, f"{scene_name} exists")
    actions = cls.trigger_map.get(Trigger.ON_NEW_SCENE, []) if cls else []
    crys = [cfg for a, cfg in actions if a == Action.CRYSTALLIZE]
    check(len(crys) == 1, f"{scene_name} has exactly one crystallize action")
    if crys:
        check(crys[0].get("from") == "state", f"{scene_name} crystallize from=state")
        check(f"{subj}.entries[{{{{ name }}}}] ._last_state".replace(" ", "") ==
              crys[0].get("target", "").replace(" ", ""),
              f"{scene_name} crystallize target -> {subj}.entries[_last_state]")

# (2) private target on the entities
for ent in ("Character", "Group", "Element"):
    cls = sp.definitions.get(ent)
    names = [f.name for f in cls.get_fields()] if cls else []
    check("_last_state" in names, f"{ent} has _last_state field")

# (3) engine promotion
from dayna_ss.agents.summarizer.core import Summarizer  # noqa: E402

fake = types.SimpleNamespace(last=types.SimpleNamespace(schema_parser=sp))
data = {
    "current_scene": {"now": {"who": {"characters": [{"name": "Kira", "state": {"location": "Hall"}}]}}},
    "characters": {"entries": {"Kira": {}}},
}
Summarizer._crystallize_scene_state(fake, data)
got = data["characters"]["entries"]["Kira"].get("_last_state")
check(got == {"location": "Hall"}, f"crystallize promoted state onto entity (got {got})")

# (4) a cast name that only re-spells an existing key promotes onto that key
data2 = {
    "current_scene": {"now": {"who": {"characters": [
        {"name": "Soren Hakari", "state": {"location": "Yard"}},
        {"name": "Kira", "state": {"location": "Hall"}},
    ]}}},
    "characters": {"entries": {"Soren_Hakari": {}, "Kira": {}}},
}
Summarizer._crystallize_scene_state(fake, data2)
check(list(data2["characters"]["entries"]) == ["Soren_Hakari", "Kira"],
      f"a re-spelled cast name does not mint a new entity key: {list(data2['characters']['entries'])}")
check(data2["characters"]["entries"]["Soren_Hakari"].get("_last_state") == {"location": "Yard"},
      "the re-spelled name promotes onto the existing entry")
check(data2["characters"]["entries"]["Kira"].get("_last_state") == {"location": "Hall"},
      "the exact-match entry still promotes")

# (5) a cast name with no entity entry is skipped, never minted
data3 = {
    "current_scene": {"now": {"who": {"characters": [{"name": "Ghost", "state": {"location": "Nowhere"}}]}}},
    "characters": {"entries": {"Kira": {}}},
}
Summarizer._crystallize_scene_state(fake, data3)
check(list(data3["characters"]["entries"]) == ["Kira"],
      f"an unmatched cast name is skipped, not minted: {list(data3['characters']['entries'])}")

failed = [m for ok, m in checks if not ok]
for ok, m in checks:
    print(("PASS" if ok else "FAIL"), m)
print(f"\n{len(checks) - len(failed)}/{len(checks)} passed")
sys.exit(1 if failed else 0)