"""Hermetic checks for the schema-derived subject name registry."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import SUBJECTS, SubjectNames, configure_subject_names  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json"

# Defaults are the role names, so an unconfigured registry matches the literals.
fresh = SubjectNames()
check(
    (fresh.characters, fresh.groups, fresh.elements, fresh.events) == ("characters", "groups", "elements", "events"),
    "unconfigured roles default to their own names",
)
check((fresh.arcs, fresh.knowledge, fresh.current_scene, fresh.general_info)
      == ("arcs", "knowledge", "current_scene", "general_info"),
      "unconfigured optional roles default to their own names")

# A renamed schema key resolves through the struct name.
configure_subject_names({"people": "Characters", "events": "Events"})
check(SUBJECTS.characters == "people", "a renamed Characters subject key propagates to the role")
check(SUBJECTS.events == "events", "an unchanged subject key stays as-is")
check(SUBJECTS.knowledge == "knowledge", "a role absent from the schema keeps its default")
configure_subject_names(None)
check(SUBJECTS.characters == "characters", "reconfiguring with None restores the defaults")

# The real schema binds every role to the key its `subjects` map declares.
parser = SchemaParser(SCHEMA)
configure_subject_names(parser.schema.get("subjects"))
for role in ("characters", "groups", "elements", "events", "arcs", "knowledge", "current_scene", "general_info"):
    check(getattr(SUBJECTS, role) in parser.subjects, f"role {role} resolves to a declared subject key")
check(SUBJECTS.characters == "characters", "example schema: characters key")
check(SUBJECTS.current_scene == "current_scene", "example schema: current_scene key")

import json  # noqa: E402
import tempfile  # noqa: E402

from dayna_ss.rag.structured_rag.entity_graph import EntityGraph  # noqa: E402

# The graph build derives subject filenames from the registry, so a renamed
# subject key must still load.
with tempfile.TemporaryDirectory() as tmp:
    chat = Path(tmp)
    (chat / "people.json").write_text(
        json.dumps({"entries": {"Kira": {"name": "Kira"}}}), encoding="utf-8"
    )
    configure_subject_names({"people": "Characters"})
    graph = EntityGraph(chat, persist=False, schema_classes={"Characters": parser.definitions.get("Characters")})
    check("character:Kira" in graph.nodes, "a renamed characters subject file still builds its nodes")
configure_subject_names(parser.schema.get("subjects"))

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
