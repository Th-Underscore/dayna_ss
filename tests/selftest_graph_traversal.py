"""Hermetic checks for the decay traversal and the convergence pass."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.rag.structured_rag.decay_config import DecayConfig  # noqa: E402
from dayna_ss.rag.structured_rag.entity_graph import EntityGraph  # noqa: E402
from dayna_ss.rag.structured_rag.entity_graph_types import Relationship  # noqa: E402
from dayna_ss.rag.structured_rag.retriever_relevance import RetrieverRelevanceMixin  # noqa: E402
from dayna_ss.utils.schema_parser import SchemaParser  # noqa: E402
from dayna_ss.utils.subject_names import configure_subject_names  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


def make_graph(edges):
    g = EntityGraph.__new__(EntityGraph)
    g.nodes = {}
    g.relationships = [
        Relationship(source_id=s, target_id=t, relation="rel", status="",
                     field_name=f, importance=imp)
        for (s, t, f, imp) in edges
    ]
    g.adjacency = {}
    g.adjacency_built = True
    return g


# 1. Every entry of a field's target list is traversed, not only the last one.
FIELD_MAP = {
    "character": {"relationships": [
        {"target_type": "character", "direction": "outgoing"},
        {"target_type": "element", "direction": "outgoing"},
    ]},
}
g = make_graph([
    ("character:A", "character:B", "relationships", 75),
    ("character:A", "element:E", "relationships", 75),
])
scoring, _ = g.traverse_graph_detailed(
    {"character": {"A"}}, initial_relevance={"character:A": 75.0},
    field_map=FIELD_MAP, decay_config=DecayConfig(),
)
check(scoring["character"].get("B") == 75.0, "the first target entry of a field is traversed")
check(scoring["element"].get("E") == 75.0, "the last target entry of a field is traversed")

# 2. A seed reached from another seed keeps its direct 1-hop edge at full strength.
FIELD_MAP2 = {
    "character": {"knows": [{"target_type": "knowledge", "direction": "outgoing"}]},
    "group": {"characters": [{"target_type": "character", "direction": "outgoing"}]},
}
g2 = make_graph([
    ("group:G", "character:A", "characters", 50),
    ("character:A", "knowledge:K", "knows", 75),
])
scoring2, _ = g2.traverse_graph_detailed(
    {"character": {"A"}, "group": {"G"}},
    initial_relevance={"character:A": 75.0, "group:G": 75.0},
    field_map=FIELD_MAP2, decay_config=DecayConfig(),
)
check(abs(scoring2["knowledge"]["K"] - 75.0) < 1e-6,
      "a seed reached from another seed keeps its direct edge at full strength")


# 3. The result does not depend on edge insertion order.
edges = [
    ("group:G", "character:A", "characters", 50),
    ("character:A", "knowledge:K", "knows", 75),
    ("character:A", "element:E", "relationships", 60),
    ("element:E", "knowledge:K", "knows", 55),
]
FIELD_MAP3 = {
    "character": {
        "knows": [{"target_type": "knowledge", "direction": "outgoing"}],
        "relationships": [{"target_type": "element", "direction": "outgoing"}],
    },
    "group": {"characters": [{"target_type": "character", "direction": "outgoing"}]},
    "element": {"knows": [{"target_type": "knowledge", "direction": "outgoing"}]},
}
seeds3 = {"character": {"A"}, "group": {"G"}}
rel3 = {"character:A": 75.0, "group:G": 75.0}
s_forward, _ = make_graph(edges).traverse_graph_detailed(
    seeds3, initial_relevance=rel3, field_map=FIELD_MAP3, decay_config=DecayConfig())
s_reverse, _ = make_graph(list(reversed(edges))).traverse_graph_detailed(
    seeds3, initial_relevance=rel3, field_map=FIELD_MAP3, decay_config=DecayConfig())
check(s_forward == s_reverse, "traversal scoring is independent of edge insertion order")

# 4. A weak co-vouch does not pull a direct seed edge below its own score.
parser = SchemaParser(ROOT / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json")
configure_subject_names(parser)

CONV_MAP = {
    "character": {
        "knows": [{"target_type": "knowledge", "direction": "outgoing"}],
        "relationships": [{"target_type": "element", "direction": "outgoing"}],
    },
    "element": {"knows": [{"target_type": "knowledge", "direction": "outgoing"}]},
}
g4 = make_graph([
    ("character:A", "element:E", "relationships", 50),
    ("character:A", "knowledge:K", "knows", 75),
    ("element:E", "knowledge:K", "knows", 75),
])
g4.get_schema_relationship_map = lambda: CONV_MAP


class _Stub(RetrieverRelevanceMixin):
    def __init__(self, graph):
        self.entity_graph = graph


out = _Stub(g4)._unified_entity_aggregation({"character": {"A"}}, 75, 10, DecayConfig())
check(out.get("knowledge", {}).get("K") is not None,
      "a direct seed edge survives a weak co-vouch at the final threshold")
check(out.get("knowledge", {}).get("K", 0.0) >= 75.0,
      "the converged score never falls below the best single path")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
