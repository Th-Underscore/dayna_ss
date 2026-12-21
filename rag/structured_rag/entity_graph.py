"""
Entity Graph for structured relationship tracking.

Provides a graph-based representation of story entities (characters, groups, events, etc.)
and their relationships. Designed to be extensible for schema-driven configuration.
"""

from pathlib import Path

from .entity_graph_build import EntityGraphBuildMixin
from .entity_graph_query import EntityGraphQueryMixin
from .entity_graph_storage import EntityGraphStorageMixin
from .entity_graph_types import (
    PATH_CAP_PER_RECORD,
    TOTAL_PATH_CAP,
    EdgeRef,
    EntityNode,
    EntityPath,
    PathRecord,
    Relationship,
)

__all__ = [
    "EntityGraph",
    "EntityNode",
    "Relationship",
    "EdgeRef",
    "EntityPath",
    "PathRecord",
    "PATH_CAP_PER_RECORD",
    "TOTAL_PATH_CAP",
]


class EntityGraph(EntityGraphBuildMixin, EntityGraphStorageMixin, EntityGraphQueryMixin):
    """
    Graph-based representation of story entities and their relationships.

    Uses schema-driven configuration when schema_classes are provided,
    otherwise falls back to hardcoded parsing.
    """

    def __init__(self, history_path: Path, persist: bool = True, schema_classes: dict | None = None, subject_structs: dict | None = None):
        """
        Initialize the entity graph.

        Args:
            history_path: Path to the history directory containing subject JSON files.
            persist: Whether to save/load graph from disk for debugging.
            schema_classes: Optional dict of ParsedSchemaClass objects for schema-driven building.
        """
        self.history_path = Path(history_path)
        self.persist = persist
        self.schema_classes = schema_classes or {}
        self.subject_structs = subject_structs or {}

        self.nodes: dict[str, EntityNode] = {}
        self.relationships: list[Relationship] = []

        self.adjacency: dict[str, dict[str, set[str]]] = {}  # source_type -> target_type -> {target_ids}
        self.adjacency_built: bool = False

        self.source_fingerprint: dict = {}
        self._load_or_build()


