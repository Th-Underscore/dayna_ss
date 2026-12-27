"""Hermetic checks for knowledge selection by decayed relevance and the stance line."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.rag.structured_rag.context_retriever import StoryContextRetriever  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import SUBJECTS, configure_subject_names, graph_schema_classes  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


parser = SchemaParser(ROOT / "user_data/example/schemas/subjects_schema_noschema.json")
configure_subject_names(parser)

r = StoryContextRetriever.__new__(StoryContextRetriever)
r.schema_classes = graph_schema_classes(parser)
knowledge = SUBJECTS.get("knowledge")

# 1. Entries below the declared threshold are dropped; the stored data is untouched.
data = {"entries": {
    "a": {"fact": "known by a scene character"},
    "b": {"fact": "weakly linked"},
    "c": {"fact": "orphan"},
}}
unified = {"knowledge": {"a": 75.0, "b": 40.0}}
filtered, dropped = r._filter_entries_by_relevance(knowledge, data, unified)
check(list(filtered["entries"]) == ["a"], f"only the entry clearing the threshold survives: {list(filtered['entries'])}")
check(dropped == {"b", "c"}, f"both dropped entries are reported: {dropped}")
check(len(data["entries"]) == 3, "the stored subject is not mutated")
check(knowledge.retrieval.get("importance_threshold") == 75, "knowledge declares its threshold in the schema")

# 1b. With no relevance signal at all (no scores for the subject), nothing is dropped.
no_signal, no_dropped = r._filter_entries_by_relevance(knowledge, data, {})
check(list(no_signal["entries"]) == ["a", "b", "c"], f"absent relevance signal keeps every entry: {list(no_signal['entries'])}")
check(no_dropped == set(), f"nothing is reported dropped without a signal: {no_dropped}")

# 1c. A scores map covering only a sliver of the subject is not a signal either —
#     the entries it does not mention score 0.0 by default (s164: one `knows` edge,
#     knowledge retrieved 32 -> 1 of 69).
many = {"entries": {f"k{i}": {"fact": f"fact {i}"} for i in range(10)}}
thin, thin_dropped = r._filter_entries_by_relevance(knowledge, many, {"knowledge": {"k0": 75.0}})
check(list(thin["entries"]) == [f"k{i}" for i in range(10)], f"one scored entry of ten keeps the subject whole: {len(thin['entries'])}")
check(thin_dropped == set(), f"nothing is reported dropped on a sliver signal: {thin_dropped}")
wide, wide_dropped = r._filter_entries_by_relevance(
    knowledge, many, {"knowledge": {f"k{i}": (75.0 if i < 6 else 40.0) for i in range(10)}})
check(list(wide["entries"]) == [f"k{i}" for i in range(6)], f"a real signal still filters: {list(wide['entries'])}")
check(wide_dropped == {"k6", "k7", "k8", "k9"}, f"the below-threshold entries are still reported: {wide_dropped}")

# 2. Relationship targets that were dropped or removed stop rendering as dangling references.
result = SimpleNamespace(subjects={
    "characters": {
        "entries": {"Kira": {"knows": {"a": "knows", "b": "suspects", "gone": "knows"},
                             "milestones": {"m1": {"importance": 60}}}},
    },
    "knowledge": filtered,
})
r._prune_dangling_targets(result)
check(list(result.subjects["characters"]["entries"]["Kira"]["knows"]) == ["a"],
      f"unselected and removed knows targets are pruned: {result.subjects['characters']['entries']['Kira']['knows']}")
check(list(result.subjects["characters"]["entries"]["Kira"]["milestones"]) == ["m1"],
      "targets whose subject is not entries-shaped are left alone (archive buckets)")

# 3. The stance line lists who knows the item and who in the scene is unaware, with
#    mention spellings resolved to entry keys (no duplicate, holder never unaware).
scene = {"characters": {"Kira", "Soren", "Examiner", "the Examiner"}, "elements": {"Ember Annex"}}
result.subjects["characters"]["entries"]["the Examiner"] = {"knows": {"a": "suspects"}}
r._annotate_entry_stances(result, scene)
stance = result.subjects["knowledge"]["entries"]["a"].get("_stance")
check(stance == "knows: Kira | suspects: the Examiner | unaware: Soren", f"stance line: {stance!r}")
check("_stance" not in filtered["entries"]["a"], "the annotation is applied to a copy")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
