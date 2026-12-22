"""Hermetic checks for the schema-derived subject descriptor registry."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import SUBJECTS, SubjectRegistry, configure_subject_names  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


SCHEMA = ROOT / "user_data" / "example" / "schemas" / "subjects_schema_sceneagg.json"

# An unconfigured registry falls back to the conventional subject keys.
fresh = SubjectRegistry()
check(fresh.scene_key() == "current_scene", "unconfigured scene key defaults to current_scene")
check(fresh.world_info_key() == "general_info", "unconfigured world-info key defaults to general_info")
check(fresh.archive_key() == "events", "unconfigured archive key defaults to events")
check(fresh.all() == [], "unconfigured registry holds no descriptors")

# A renamed schema key resolves through its struct name.
configure_subject_names(subjects={"people": {"struct": "Characters"}, "events": {"struct": "Events"}})
check(SUBJECTS.key_for_struct("Characters") == "people", "a renamed Characters subject key propagates")
check(SUBJECTS.key_for_struct("Events") == "events", "an unchanged subject key stays as-is")
check(SUBJECTS.key_for_struct("Knowledge") is None, "an absent subject has no key")

# The real schema binds every subject, and shapes come from the declared structs.
parser = SchemaParser(SCHEMA)
configure_subject_names(parser)
for key in ("characters", "groups", "elements", "events", "arcs", "knowledge", "current_scene", "general_info"):
    check(SUBJECTS.get(key) is not None, f"subject {key} is registered")
check(SUBJECTS.scene_key() == "current_scene", "example schema: scene key")
check(SUBJECTS.world_info_key() == "general_info", "example schema: world-info key")
check(SUBJECTS.archive_key() == "events", "example schema: archive key")

check(SUBJECTS.get("characters").shape == "entries", "characters derives the entries shape")
check(SUBJECTS.get("characters").entry == "Character", "characters derives its entry struct")
check(SUBJECTS.get("events").shape == "archive", "events derives the archive shape")
check(
    set(SUBJECTS.get("events").archive_buckets) == {"offscreen", "scenes", "chapters", "beats"},
    "events derives its archive buckets from the declared map fields",
)
check(SUBJECTS.get("arcs").shape == "entries", "arcs (bare entries map) derives the entries shape")
check(SUBJECTS.get("current_scene").shape == "singleton", "current_scene derives the singleton shape")
check(SUBJECTS.get("general_info").shape == "singleton", "general_info derives the singleton shape")

check(
    {d.key for d in SUBJECTS.cast_subjects()} == {"characters", "groups", "elements"},
    "scene-cast membership derives from the scene struct's who fields",
)
check(
    {d.key for d in SUBJECTS.decay_subjects()} == {"characters", "groups", "elements", "events", "knowledge"},
    "decay traits come from the schema (knowledge decays too)",
)
check(
    [d.key for d in SUBJECTS.ordered()] == ["characters", "groups", "elements", "events"],
    "retrieval order comes from the schema",
)

# Retrieval traits: enrich is implied by the entry struct's relationship_format
# and overridable via an explicit `enrich` list; cap/threshold are declared.
chars = SUBJECTS.get("characters")
check(
    chars.enrich_fields == ("relationships", "group_status", "milestones", "knows"),
    "enrich is implied by the entry struct's relationship_format",
)
check(SUBJECTS.get("elements").cap == 25, "elements declare a cap of 25")
check(SUBJECTS.get("events").cap == 8, "events declare a cap of 8")
check(chars.cap is None, "characters are uncapped")
check(chars.importance_threshold == 75, "importance_threshold comes from the schema")
check(SUBJECTS.get("knowledge").enrich_fields == (), "knowledge has no relationship fields to enrich")
check(chars.entity_type == "character", "entity_type derives from the entry struct")
check(SUBJECTS.get("events").entity_type == "event", "archive entity_type derives from the container struct")
check(SUBJECTS.get("arcs").entity_type == "arc", "arcs entity_type derives from the entry struct")

configure_subject_names(subjects={
    "people": {"struct": "Characters", "entry": "Character", "retrieval": {"enrich": ["relationships"]}},
})
check(
    SUBJECTS.get("people").enrich_fields == ("relationships",),
    "an explicit enrich list overrides the relationship_format default",
)
configure_subject_names(parser)

from dayna_ss.rag.structured_rag.entity_graph import EntityGraph  # noqa: E402

# The graph build derives subject filenames from the registry, so a renamed
# subject key must still load.
with tempfile.TemporaryDirectory() as tmp:
    chat = Path(tmp)
    (chat / "people.json").write_text(
        json.dumps({"entries": {"Kira": {"name": "Kira"}}}), encoding="utf-8"
    )
    configure_subject_names(subjects={"people": {"struct": "Characters", "entry": "Character"}})
    graph = EntityGraph(chat, persist=False, schema_classes={"Characters": parser.definitions.get("Characters")})
    check("character:Kira" in graph.nodes, "a renamed characters subject file still builds its nodes")
configure_subject_names(parser)

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
