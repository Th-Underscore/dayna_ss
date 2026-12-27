"""Hermetic checks for merge_underscore_preserve on lists.

A list replacement longer than the current value must keep every new item
(the zip with old_list used to silently truncate growth to the current
length, so the scene cast and wearing/carrying lists could never grow).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO.parent.parent, REPO.parent):
    sys.path.insert(0, str(p))

from dayna_ss.utils.path_utils import (  # noqa: E402
    merge_underscore_preserve,
    strip_underscore_keys,
)

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


# Growth: 5-item list replaces a 2-item list
old = [
    {"name": "Kira Hakari", "state": {"location": "a"}, "_message_node": "1_1_1"},
    {"name": "Soren Hakari", "state": {"location": "b"}},
]
new = [
    {"name": "Kira Hakari", "state": {"location": "a2"}},
    {"name": "Soren Hakari", "state": {"location": "b2"}},
    {"name": "the rail-side visitor", "state": {"location": "c"}},
    {"name": "the rope-side visitor", "state": {"location": "d"}},
    {"name": "Orrel Vance", "state": {"location": "e"}},
]
out = merge_underscore_preserve(new, old)
check(len(out) == 5, "growth: 5 new items over 2 old keeps all 5")
check([x["name"] for x in out] == [x["name"] for x in new], "growth: names preserved in order")
check(out[0]["_message_node"] == "1_1_1", "growth: underscore key restored on surviving index")
check("_message_node" not in out[1], "growth: no underscore key invented on items without one")

# Underscore keys in new data beyond old length are stripped
new_under = [
    {"name": "A"},
    {"name": "B", "_injected": True, "state": {"x": 1, "_y": 2}},
]
out = merge_underscore_preserve(new_under, [{"name": "A"}])
check(len(out) == 2, "growth: item with underscore keys kept")
check("_injected" not in out[1] and "_y" not in out[1]["state"], "growth: new-item underscore keys stripped")

# Old data not a list (scalar/None/dict) -> all new items kept, underscore keys stripped
out = merge_underscore_preserve(
    [{"name": "A", "_x": 1}, {"name": "B"}], "not-a-list"
)
check(len(out) == 2, "non-list old: all new items kept")
check("_x" not in out[0], "non-list old: underscore keys stripped")

# Empty old list (wearing / carrying) accepts the new items
out = merge_underscore_preserve(["Academy uniform", "boots"], [])
check(out == ["Academy uniform", "boots"], "empty old list: string list grows")
out = merge_underscore_preserve(
    [{"name": "hearth-lamp", "state": {"location": "floor"}}], []
)
check(len(out) == 1 and out[0]["name"] == "hearth-lamp", "empty old list: object list grows")

# Shrink still works (new list shorter than old)
out = merge_underscore_preserve([{"name": "Kira Hakari"}], old)
check(len(out) == 1, "shrink: 1 new over 2 old keeps 1")
check(out[0]["_message_node"] == "1_1_1", "shrink: underscore key still restored")

# Nested lists grow too (list inside a dict replacement)
out = merge_underscore_preserve(
    {"state": {"wearing": ["coat", "boots"], "carrying": ["basket"]}},
    {"state": {"wearing": [], "carrying": []}},
)
check(out["state"]["wearing"] == ["coat", "boots"], "nested list grows")
check(out["state"]["carrying"] == ["basket"], "nested list grows (2nd field)")

# Scalars pass through
check(merge_underscore_preserve("x", "y") == "x", "scalar passes through")
check(merge_underscore_preserve(None, {"a": 1}) is None, "None passes through")

# strip_underscore_keys still strips deeply
s = strip_underscore_keys({"a": {"_b": 1, "c": [{"_d": 2, "e": 3}]}})
check(s == {"a": {"c": [{"e": 3}]}}, "strip_underscore_keys recursion intact")

passed = sum(ok for ok, _ in checks)
for ok, msg in checks:
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
