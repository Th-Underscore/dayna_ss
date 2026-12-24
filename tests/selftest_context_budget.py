"""Hermetic checks for the context-budget last resort (trim_to_budget)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.rag.structured_rag.context_retriever import RetrievalContext  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


parser = SchemaParser(ROOT / "user_data/example/schemas/subjects_schema_noschema.json")
configure_subject_names(parser)


def make_ctx():
    return RetrievalContext(
        subjects={
            "characters": {"entries": {
                "Kira": {"status": "here", "importance": {"score": 90}},
                "Soren": {"status": "elsewhere", "importance": {"score": 40}},
            }},
            "elements": {"entries": {
                "Ember Annex": {"kind": "location", "description": "x" * 400, "importance": {"score": 80}},
                "Wick": {"kind": "item", "description": "y" * 400, "importance": {"score": 20}},
                "Bell": {"kind": "item", "description": "z" * 400, "importance": {"score": 30}},
            }},
            "knowledge": {"entries": {
                "fact_one": {"fact": "a", "importance": {"score": 70}},
                "fact_two": {"fact": "b", "importance": {"score": 10}},
            }},
            "current_scene": {"now": {"what": "the annex"}},
            "general_info": {"synopsis": "the story so far"},
        },
        relevant_entities={
            "character": {"Kira": 90.0, "Soren": 40.0},
            "element": {"Ember Annex": 80.0, "Wick": 20.0, "Bell": 30.0},
            "knowledge": {"fact_one": 70.0, "fact_two": 10.0},
        },
        scene_entities={"characters": {"Kira"}, "elements": {"Ember Annex"}},
    )


def size_of(ctx):
    return len(json.dumps(ctx.subjects, default=str))


ctx = make_ctx()
total = size_of(ctx)
check(ctx.trim_to_budget(total + 10) == 0, "a budget above the total drops nothing")

ctx = make_ctx()
dropped = ctx.trim_to_budget(total - 500)
check(dropped > 0, f"a tight budget drops entries: {dropped}")
check(size_of(ctx) <= total - 500, f"the trimmed context fits the budget: {size_of(ctx)} <= {total - 500}")
check("Kira" in ctx.subjects["characters"]["entries"], "a scene-cast anchor is never dropped")
check("Ember Annex" in ctx.subjects["elements"]["entries"], "a scene-cast element is never dropped")
check("current_scene" in ctx.subjects and "general_info" in ctx.subjects,
      "the scene and world-info subjects are never dropped")
check("Wick" not in ctx.subjects["elements"]["entries"],
      f"the lowest-relevance entry of the largest subject goes first: {list(ctx.subjects['elements']['entries'])}")

ctx = make_ctx()
ctx.subjects = {"current_scene": {"now": {}}, "general_info": {"synopsis": "s" * 500}}
check(ctx.trim_to_budget(10) == 0, "nothing is dropped when only protected subjects remain")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
