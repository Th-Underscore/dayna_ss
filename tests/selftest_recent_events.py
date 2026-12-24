"""Hermetic checks for the last-N-scenes recency channel in events selection."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.rag.structured_rag.context_retriever import StoryContextRetriever  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import SUBJECTS, configure_subject_names  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


parser = SchemaParser(ROOT / "user_data/example/schemas/subjects_schema_noschema.json")
configure_subject_names(parser)

desc = SUBJECTS.get(SUBJECTS.archive_key())
check(desc is not None and desc.recent_for("scenes") == 3, f"schema declares recent for scenes: {getattr(desc, 'recent', None)}")
check(desc is not None and desc.recent_for("chapters") == 2, f"schema declares recent for chapters: {getattr(desc, 'recent', None)}")
check(desc is not None and desc.recent_for("beats") == 0, "undeclared buckets get no recency guarantee")
check(desc is not None and desc.cap == 8, f"schema declares retrieval.cap: {getattr(desc, 'cap', None)}")
arcs_desc = SUBJECTS.get("arcs")
check(arcs_desc is not None and arcs_desc.archive_type and arcs_desc.recent == 2,
      f"the arcs archive subject declares its own recent count: {getattr(arcs_desc, 'recent', None)}")


def scene(i: int) -> dict:
    return {"start": {"_message_node": f"{i}_1_1"}, "title": f"Scene {i}"}


def beat(i: int) -> dict:
    return {"start": {"_message_node": f"{i}_1_1"}, "title": f"Beat {i}"}


def make_retriever(buckets: dict):
    r = StoryContextRetriever.__new__(StoryContextRetriever)
    r.archive_buckets = lambda: buckets  # type: ignore[method-assign]
    return r


buckets = {
    "offscreen": {},
    "scenes": {f"Scene {i}": scene(i) for i in range(1, 13)},
    "chapters": [],
    "beats": {f"Beat {i}": beat(i) for i in range(1, 13)},
}
r = make_retriever(buckets)
# Context floods name matches with beats; the current scene has not started yet
# (start node far ahead). Without the recency channel the newest scenes lose.
flood = " ".join(f"Beat {i}" for i in range(1, 13))
late_scene = {"start": {"_message_node": "99_1_1"}}

picked = r._select_relevant_events(flood, late_scene, extra_events=["Scene 1"])
entries = picked["entries"]
check(len(entries) <= desc.cap, f"pooled result respects the cap: {len(entries)}")
check({"Scene 10", "Scene 11", "Scene 12"} <= set(picked["scenes"]),
      f"the 3 freshest scenes are always selected: {list(picked['scenes'])}")
check(list(picked["scenes"]) == ["Scene 10", "Scene 11", "Scene 12"],
      f"selected scenes keep chronological order: {list(picked['scenes'])}")
check("Scene 1" not in entries, "a low-priority graph pick loses to the recency channel under the cap")
check("Beat 1" in entries and "Beat 2" in entries, f"name-matched beats fill the remaining slots: {list(entries)}")

# Without name matches the graph pick fits alongside the recency scenes.
picked_graph = r._select_relevant_events("", late_scene, extra_events=["Scene 1"])
check("Scene 1" in picked_graph["entries"] and "Scene 12" in picked_graph["entries"],
      f"graph pick joins the recency scenes when slots remain: {list(picked_graph['entries'])}")
check(len(picked_graph["entries"]) == desc.cap, f"fill tops the pool up to the cap: {len(picked_graph['entries'])}")

# A generous cap admits every channel pick.
picked_all = r._select_relevant_events(flood, late_scene, max_events=50, extra_events=["Scene 1"])
check("Scene 1" in picked_all["entries"], "graph pick admitted when the cap is not binding")
check(len(picked_all["entries"]) == 24, f"all 12 scenes and 12 beats selected: {len(picked_all['entries'])}")

# Current-scene events still come before name matches.
buckets2 = {
    "offscreen": {},
    "scenes": {f"Scene {i}": scene(i) for i in range(1, 13)},
    "chapters": [],
    "beats": {f"Beat {i}": beat(i) for i in range(1, 13)},
}
r2 = make_retriever(buckets2)
picked_cur = r2._select_relevant_events("Beat 9 Beat 10", {"start": {"_message_node": "11_1_1"}})
cur_entries = picked_cur["entries"]
check("Beat 11" in cur_entries and "Beat 12" in cur_entries,
      f"current-scene events outrank name matches: {list(cur_entries)}")
check(len(cur_entries) <= desc.cap, f"current-scene selection is capped too: {len(cur_entries)}")

# Chapters (a bucket without range nodes) follow insertion order: the freshest first.
buckets_ch = {
    "offscreen": {},
    "scenes": {},
    "chapters": {f"Chapter {i}": {"title": f"Chapter {i}", "summary": "s"} for i in range(1, 13)},
    "beats": {},
}
r3 = make_retriever(buckets_ch)
picked_ch = r3._select_relevant_events("", None)
check(len(picked_ch["chapters"]) <= desc.cap, f"the chapters pool respects the cap: {len(picked_ch['chapters'])}")
check(list(picked_ch["chapters"]) == [f"Chapter {i}" for i in range(5, 13)],
      f"the freshest chapters are kept, newest last: {list(picked_ch['chapters'])}")

# The trim helper keeps the newest records for every archive payload shape.
check(list(StoryContextRetriever._trim_recent({"a": 1, "b": 2, "c": 3}, 2)) == ["b", "c"],
      "dict payload trimmed to the newest records")
check(set(StoryContextRetriever._trim_recent({"entries": {"a": {}, "b": {}, "c": {}}}, 2)["entries"]) == {"b", "c"},
      "entries-wrapped payload trimmed to the newest records")
check(StoryContextRetriever._trim_recent([1, 2, 3, 4], 2) == [3, 4], "list payload trimmed to the newest records")
check(StoryContextRetriever._trim_recent({"a": 1}, 5) == {"a": 1}, "trim is a no-op below the limit")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
