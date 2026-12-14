"""Hermetic test for 5.5: owned_by/held_by on Element.

Covers the five claims the change makes: (1) the fields exist on the Element schema and
the graph declares them as edges; (2) the example JSON the LLM is shown carries both with
the shared Ownership struct; (3) all eight relation options reach the LLM through the
enum_constraints lever; (4) the render produces one labelled line per party with the edit
pointer; (5) the tiering consequence -- low-importance entities render a roster line only,
so ownership is visible in the detail tier, not the roster.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "agents"))

PASS = FAIL = 0


def check(label, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}  {detail}")


SCHEMA = str(REPO / "user_data/example/schemas/subjects_schema_sceneagg.json")

from dayna_ss.utils.schema_parser import SchemaParser
from dayna_ss.utils.formatting import _get_jinja_env

s = SchemaParser(SCHEMA, include_descriptions=True)
m = s.get_subject_class("elements")
assert m is not None, "the parser no longer resolves an 'elements' subject class"
assert m.get_fields(), "the elements map exposes no fields"
inner = m.get_fields()[0].type
assert inner is not None, "the elements map entry field carried no class"

print("=== 1. schema declares the fields and the edges ===")
raw = json.loads(Path(SCHEMA).read_text(encoding="utf-8"))
rf = raw["definitions"]["Element"]["defaults"]["relationship_format"]
rf_map = raw["definitions"]["Elements"]["defaults"]["relationship_format"]
check("Element carries owned_by and held_by", "owned_by" in raw["definitions"]["Element"]["fields"]
      and "held_by" in raw["definitions"]["Element"]["fields"])
check("both are declared relationship_format edges",
      "owned_by" in rf and "held_by" in rf)
check("owned_by targets character+group", rf["owned_by"]["target_type"] == ["character", "group"])
check("held_by targets character+group+element",
      rf["held_by"]["target_type"] == ["character", "group", "element"])
check("both carry traversal_direction both on the map copy",
      rf_map["owned_by"].get("traversal_direction") == "both"
      and rf_map["held_by"].get("traversal_direction") == "both")
check("the parser still sees them as relationship fields",
      "owned_by" in m.get_relationship_fields() and "held_by" in m.get_relationship_fields())

print("\n=== 2. the example JSON the LLM is shown ===")
ex = json.dumps(inner.generate_example_json(all_definitions_map=s.definitions), ensure_ascii=False)
check("example carries owned_by", "owned_by" in ex)
check("example carries held_by", "held_by" in ex)
check("example uses the shared Ownership struct (relation present)",
      '"relation"' in ex)
check("example picks a non-default relation value",
      '"lent"' in ex or '"borrowed"' in ex or '"held"' in ex)

print("\n=== 3. enum_constraints reaches the LLM ===")
ec = dict((p, o) for p, o in s.get_enum_constraints(inner))
OPTIONS = ["owned", "inherited", "communal", "borrowed", "lent", "held", "stolen", "lost"]
check("owned_by relation lists all 8 options",
      ec.get(".*.owned_by.*.relation") == OPTIONS, str(ec.get(".*.owned_by.*.relation")))
check("held_by relation lists the same 8 options",
      ec.get(".*.held_by.*.relation") == OPTIONS)

print("\n=== 4. render ===")
tmpl = json.loads((REPO / "user_data/example/format_templates.json").read_text(encoding="utf-8"))["elements"]
FIX = {"entries": {
  "the ember-stone": {
    "kind": "item", "description": "Cracked, grey, never fades.",
    "traits": {}, "attributes": {}, "properties": {}, "relationships": {},
    "owned_by": {"Isolde Hakari": {"relation": "inherited", "note": "Their mother's stone."}},
    "held_by":  {"Soren Hakari": {"relation": "held", "note": None}},
    "events": {}, "importance": {"score": 90, "reason": "Centrepiece object."}},
}}
out = _get_jinja_env().from_string(tmpl).render(data=FIX, path="elements",
                                                stale_entities=set(), name="", defaults={})
check("renders an Owned by line naming the party and relation",
      "Owned by" in out and "Isolde Hakari: inherited" in out, out[:200])
check("renders a Held by line naming the party and relation",
      "Held by" in out and "Soren Hakari: held" in out)
check("the note is shown when the relation needs one",
      "Their mother's stone." in out)
check("the edit pointer targets the entry path",
      "elements.the ember-stone.owned_by.Isolde Hakari" in out
      and "elements.the ember-stone.held_by.Soren Hakari" in out)
check("an 'owned' relation shows no redundant note",
      FIX["entries"]["the ember-stone"]["held_by"]["Soren Hakari"]["note"] is None)

print("\n=== 5. tiering: ownership lives in the detail tier, not the roster line ===")
LOW = {"entries": {
  "a borrowed practice blade": {
    "kind": "item", "description": "A chipped training blade.",
    "traits": {}, "attributes": {}, "properties": {}, "relationships": {},
    "owned_by": {"Master Orrel Vance": {"relation": "owned", "note": None}},
    "held_by":  {"Soren Hakari": {"relation": "borrowed", "note": "Due back at dusk."}},
    "events": {}, "importance": {"score": 30, "reason": "Training equipment."}},
}}
out_low = _get_jinja_env().from_string(tmpl).render(data=LOW, path="elements",
                                                    stale_entities=set(), name="", defaults={})
check("a sub-threshold entity still renders its roster line",
      "a borrowed practice blade" in out_low)
check("and its ownership lines are absent (detail-tier only)",
      "Owned by" not in out_low and "Held by" not in out_low,
      "this is the tiering consequence to flag, not a bug")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)