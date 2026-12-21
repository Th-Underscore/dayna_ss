"""Value types shared by the entity graph build, storage and query layers."""
from dataclasses import dataclass, field


@dataclass
class EntityNode:
    """Represents a single entity in the graph."""
    id: str
    type: str  # e.g., "character", "group", "event", "scene", "chapter", "arc"
    name: str
    data: dict = field(default_factory=dict)
    relationships: dict[str, list[dict]] = field(default_factory=dict)  # target_id -> list of relationship dicts


@dataclass
class Relationship:
    """Represents a single relationship between two entities."""
    source_id: str
    target_id: str
    relation: str  # e.g., "brother", "enemy", "member"
    status: str  # e.g., "Family", "Rebel Force"
    field_name: str = ""
    importance: int = 0
    importance_reason: str = ""
    faction: str = "neutral"  # "positive", "negative", "neutral"
    bidirectional: bool = False
    aliases: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    scenes: list[int] = field(default_factory=list)


@dataclass
class EdgeRef:
    target_id: str
    importance: int
    relation: str
    faction: str


@dataclass
class EntityPath:
    edges: list[EdgeRef]
    path_min: int
    depth: int
    source_entity_id: str
    effective_imp: float


@dataclass
class PathRecord:
    name: str
    entity_type: str
    paths: list[EntityPath]
    best_effective: float
    source_ids: set[str]


PATH_CAP_PER_RECORD = 64
TOTAL_PATH_CAP = 20000


def _trim_path_record(record: "PathRecord", cap: int = PATH_CAP_PER_RECORD) -> None:
    """Keep only the top-`cap` paths by effective importance.

    Scoring only reads ``record.best_effective`` and ``record.source_ids``
    (both updated on every candidate regardless of trimming), so dropping
    dominated paths does not change final relevance scores.
    """
    if len(record.paths) > cap:
        record.paths.sort(key=lambda p: p.effective_imp, reverse=True)
        del record.paths[cap:]
