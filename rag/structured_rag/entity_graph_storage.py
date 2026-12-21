"""
Entity Graph for structured relationship tracking.

Provides a graph-based representation of story entities (characters, groups, events, etc.)
and their relationships. Designed to be extensible for schema-driven configuration.
"""

from pathlib import Path

from ...utils.helpers import load_json, save_json, _DEBUG, _SUCCESS, _RESET
from ...utils.subject_names import SUBJECTS
from .entity_graph_types import (
    EntityNode,
    Relationship,
)
from ...utils.log import log


class EntityGraphStorageMixin:
    def _load_or_build(self):
        """Load from disk or build from source files."""
        graph_path = self.history_path / "entity_graph.json"

        if self.persist and graph_path.exists():
            # Check if source files have changed
            self.source_fingerprint = self._compute_source_fingerprint()
            data = load_json(graph_path)
            saved_fingerprint = data.get("source_fingerprint", {})

            if self.source_fingerprint == saved_fingerprint:
                self._load_from_disk(graph_path)
            else:
                log.info(f"{_DEBUG}Source files have changed, rebuilding entity graph...{_RESET}")
                self._build_from_source_files()
                self._save_to_disk(graph_path)
        else:
            self._build_from_source_files()
            self.source_fingerprint = self._compute_source_fingerprint()
            if self.persist:
                self._save_to_disk(graph_path)

    def _compute_source_fingerprint(self) -> dict:
        """Compute fingerprint of source files based on modification times."""
        fingerprint = {}
        source_files = [
            f"{SUBJECTS.characters}.json",
            f"{SUBJECTS.groups}.json",
            f"{SUBJECTS.elements}.json",
            f"{SUBJECTS.events}.json",
            f"{SUBJECTS.arcs}.json",
        ]

        for filename in source_files:
            file_path = self.history_path / filename
            if file_path.exists():
                fingerprint[filename] = file_path.stat().st_mtime
            else:
                fingerprint[filename] = None

        return fingerprint

    def _load_from_disk(self, graph_path: Path):
        """Load graph from JSON file."""
        data = load_json(graph_path)

        self.nodes = {
            node_id: EntityNode(
                id=node_data["id"],
                type=node_data["type"],
                name=node_data["name"],
                data=node_data.get("data", {}),
                relationships=node_data.get("relationships", {})
            )
            for node_id, node_data in data.get("nodes", {}).items()
        }

        self.relationships = [
            Relationship(
                source_id=r["source_id"],
                target_id=r["target_id"],
                relation=r["relation"],
                status=r["status"],
                importance=r.get("importance", 0),
                importance_reason=r.get("importance_reason", ""),
                faction=r.get("faction", "neutral"),
                bidirectional=r.get("bidirectional", False),
                aliases=r.get("aliases", []),
                events=r.get("events", []),
                field_name=r.get("field_name", ""),
                scenes=r.get("scenes", [])
            )
            for r in data.get("relationships", [])
        ]

        log.info(f"{_SUCCESS}Loaded entity graph with {len(self.nodes)} nodes and {len(self.relationships)} relationships{_RESET}")

    def _compute_graph_stats(self) -> dict[str, dict]:
        node_out: dict[str, list[int]] = {}
        node_in: dict[str, list[int]] = {}
        node_bidi: dict[str, int] = {}
        node_relations: dict[str, set[str]] = {}

        for r in self.relationships:
            node_out.setdefault(r.source_id, []).append(r.importance)
            node_in.setdefault(r.target_id, []).append(r.importance)
            node_relations.setdefault(r.source_id, set()).add(r.relation)
            node_relations.setdefault(r.target_id, set()).add(r.relation)
            if r.bidirectional:
                node_bidi[r.source_id] = node_bidi.get(r.source_id, 0) + 1
                if r.source_id != r.target_id:
                    node_bidi[r.target_id] = node_bidi.get(r.target_id, 0) + 1

        stats = {}
        for node_id in self.nodes:
            out_imps = node_out.get(node_id, [])
            in_imps = node_in.get(node_id, [])
            all_imps = out_imps + in_imps
            stats[node_id] = {
                "outgoing_count": len(out_imps),
                "incoming_count": len(in_imps),
                "total_connections": len(all_imps),
                "outgoing_importance_avg": round(sum(out_imps) / len(out_imps), 1) if out_imps else 0,
                "outgoing_importance_max": max(out_imps) if out_imps else 0,
                "outgoing_importance_min": min(out_imps) if out_imps else 0,
                "incoming_importance_avg": round(sum(in_imps) / len(in_imps), 1) if in_imps else 0,
                "bidirectional_count": node_bidi.get(node_id, 0),
                "relation_types": sorted(node_relations.get(node_id, set())),
            }
        return stats

    def _save_to_disk(self, graph_path: Path):
        """Save graph to JSON file for debugging."""
        node_stats = self._compute_graph_stats()
        data = {
            "source_fingerprint": self._compute_source_fingerprint(),
            "nodes": {
                node_id: {
                    "id": node.id,
                    "type": node.type,
                    "name": node.name,
                    "data": node.data,
                    "relationships": node.relationships,
                    "stats": node_stats.get(node_id, {})
                }
                for node_id, node in self.nodes.items()
            },
            "relationships": [
                {
                    "source_id": r.source_id,
                    "target_id": r.target_id,
                    "relation": r.relation,
                    "status": r.status,
                    "importance": r.importance,
                    "importance_reason": r.importance_reason,
                    "faction": r.faction,
                    "bidirectional": r.bidirectional,
                    "aliases": r.aliases,
                    "events": r.events,
                    "field_name": r.field_name,
                    "scenes": r.scenes
                }
                for r in self.relationships
            ]
        }

        save_json(data, graph_path)
        log.info(f"{_DEBUG}Saved entity graph to {graph_path}{_RESET}")

    def rebuild(self):
        """Rebuild the graph from source files."""
        self.nodes = {}
        self.relationships = []
        self._build_from_source_files()

        if self.persist:
            graph_path = self.history_path / "entity_graph.json"
            self._save_to_disk(graph_path)

    def rebuild_if_needed(self, force: bool = False):
        """
        Rebuild the graph if source files have been modified.

        Args:
            force: If True, always rebuild. If False, only rebuild if sources changed.
        """
        if force:
            self.rebuild()
            self.source_fingerprint = self._compute_source_fingerprint()
            return
        current = self._compute_source_fingerprint()
        if current == self.source_fingerprint:
            return
        self.rebuild()
        self.source_fingerprint = current

