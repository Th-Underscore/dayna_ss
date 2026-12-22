from __future__ import annotations
from typing import TYPE_CHECKING

import copy
import jsonc
import re
from dataclasses import dataclass, field
from pathlib import Path
import traceback



if TYPE_CHECKING:
    import nltk
    import spacy
    from spacy.tokens import Doc
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.core.node_parser import SimpleNodeParser
    from llama_index.core.indices.loading import load_index_from_storage
    from llama_index.core.settings import Settings
    from llama_index.core.schema import TextNode
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
else:
    nltk = None
    spacy = None
    Doc = None
    HuggingFaceEmbedding = None
    VectorStoreIndex = None
    StorageContext = None
    SimpleNodeParser = None
    load_index_from_storage = None
    Settings = None
    TextNode = None

from ...utils.helpers import (
    _ERROR,
    _GRAY,
    _RESET,
)


from ...utils.background_importer import (
    start_background_import,
)
from ...utils.log import log
from ...utils.subject_names import SUBJECTS


start_background_import("nltk")
start_background_import("spacy")
start_background_import("llama_index.core")
start_background_import("llama_index.core.node_parser", "SimpleNodeParser")
start_background_import("llama_index.core.indices.loading", "load_index_from_storage")
start_background_import("llama_index.core.settings", "Settings")
start_background_import("llama_index.core.schema", "TextNode")
start_background_import("llama_index.embeddings.huggingface", "HuggingFaceEmbedding")




def _alias_key(term) -> str:
    """Comparison key for "is this alias really another entity's own name?".

    Case- and article-insensitive, so an entry keyed "Hooded figure" and an alias
    "the Hooded Figure" compare equal.
    """
    if not isinstance(term, str):
        return ""
    s = term.lower().strip()
    for art in ("a ", "an ", "the "):
        if s.startswith(art):
            s = s[len(art):]
            break
    return re.sub(r"[^a-z0-9]", "", s)


def _pattern_or_none(term) -> str | None:
    """An LLM-written value about to be used as a regex pattern.

    LLM output is not type-trusted: a field the schema declares list[str] can
    come back as a nested list or a number, and re.search(pattern=list) raises
    TypeError — which the retrieval path's outer handler turns into an aborted
    retrieval for the whole turn. Returns the pattern, or None when the value
    cannot be one.
    """
    if isinstance(term, str) and term.strip():
        return term
    return None


@dataclass
class RetrievalContext:
    context: str = ""
    current_scene: dict[str, dict] = field(default_factory=dict)
    # Subject data keyed by subject name ("characters", "groups", etc.)
    # New subjects need a schema entry, not a dataclass field.
    subjects: dict[str, dict] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    messages_metadata: list[dict] = field(default_factory=list)
    character_status: dict[str, dict] = field(default_factory=dict)
    character_milestones: dict[str, list[dict]] = field(default_factory=dict)
    relevant_entities: dict[str, dict[str, float]] = field(default_factory=dict)
    # Strict current-scene cast (who is actually present), keyed by subject name.
    # Distinct from relevant_entities (scene cast + graph extras): the select-filter
    # roster marks these so the LLM prefers scene-present entries instead of
    # defaulting to always-present POV characters.
    scene_entities: dict[str, set[str]] = field(default_factory=dict)
    # Full stored events (unfiltered) as a separate view from the capped
    # ``events`` render block, so scene-boundary/scene-key consumers never lose
    # far-away archived scenes to the selection cap.
    events_full: dict[str, dict] = field(default_factory=dict)


# Recency window (in message-index units) promoted ahead of pure-similarity RAG
# ranking: messages within this of the newest message outrank older ones, which
# stops the retriever re-serving STALE beats (measured: the pact-hall beat was
# [1] at consecutive checkpoints) underneath the physically-recent beats.
_RAG_RECENCY_MESSAGES = 15
_RAG_ANCHOR_COUNT_DEFAULT = 5
# R10: a query naming >=2 archival units triggers the retrospective scan
_R10_MIN_UNITS = 2
_R10_MAX_RANGE = 400


class RetrieverRelationshipMixin:
    def _load_json(self, path: Path) -> dict:
        """Load and parse a JSON file."""
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return jsonc.load(f)
            except (OSError, ValueError) as e:
                log.error(f"{_ERROR}Failed to load JSON file {path}: {e}{_RESET}")
                traceback.print_exc()
        return {}

    def get_current_scene(self) -> dict:
        """Get the current scene data."""
        return self._load_json(self.subject_path(SUBJECTS.scene_key()))

    def _get_character_important_relationships(self, char_name: str, importance_threshold: int = 75) -> dict[str, list[dict]]:
        """Get a character's important relationships."""
        characters_data = self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character")
        if char_name not in characters_data:
            return {}

        char_data = characters_data[char_name]
        rels = {}

        char_rels = self._get_field_value(char_data, "Character", "relationships")
        if char_rels:
            log.info(f"{_GRAY}relationships{_RESET}: {char_rels}")
            for related_char, rel_list in char_rels.items():
                # The dotted-name split bug (no [brackets] around "Mrs.
                # Arbuthnot") left rel_list as a dict keyed by the second part
                # ({"Arbuthnot": [...]}) or a bare string. Normalize those so one
                # malformed entry can never abort the whole subject scan.
                if isinstance(rel_list, dict):
                    rel_list = [r for v in rel_list.values() for r in (v if isinstance(v, list) else [v])]
                elif not isinstance(rel_list, list):
                    continue
                important_rels = [
                    rel for rel in rel_list
                    if isinstance(rel, dict)
                    and self._get_importance(rel, "Character", "relationships") >= importance_threshold
                ]
                if important_rels:
                    rels[related_char] = important_rels

        return rels

    def _get_character_scene_relationships(
        self, char1: str, char2: str, correlation_threshold: int = 0
    ) -> dict[str, list[dict]]:
        """Get relationships between two characters in the same scene, regardless of importance."""
        characters_data = self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character")

        # Try using graph first for bidirectional relationship lookup
        if hasattr(self, 'entity_graph') and self.entity_graph:
            bidir = self.entity_graph.get_bidirectional_relationship(char1, char2)

            rels = {}
            # Check forward relationship (char1 -> char2)
            if bidir["forward"]:
                rel_list = [{
                    "relation": bidir["forward"].relation,
                    "status": bidir["forward"].status,
                    "aliases": bidir["forward"].aliases,
                    "events": bidir["forward"].events,
                    "importance": {
                        "score": bidir["forward"].importance,
                        "reason": bidir["forward"].importance_reason,
                        "faction": bidir["forward"].faction
                    }
                }]
                if bidir["forward"].importance >= correlation_threshold:
                    rels[char2] = rel_list

            if rels:
                return rels

        # Fallback to JSON-based lookup
        if char1 not in characters_data or char2 not in characters_data:
            return {}

        char_data = characters_data[char1]
        rels = {}

        char_rels = self._get_field_value(char_data, "Character", "relationships")
        if char_rels and char2 in char_rels:
            rel_list = char_rels[char2]
            scene_rels = [rel for rel in rel_list if self._get_importance(rel, "Character", "relationships") >= correlation_threshold]
            if scene_rels:
                rels[char2] = scene_rels

        return rels

    @staticmethod
    def _relationship_payload(rel) -> dict:
        return {
            "relation": rel.relation,
            "status": rel.status,
            "aliases": rel.aliases,
            "events": rel.events,
            "importance": {
                "score": rel.importance,
                "reason": rel.importance_reason,
                "faction": rel.faction,
            },
        }

    def _graph_field_relationships(
        self, desc, name: str, field: str, min_importance: int = 0
    ) -> dict[str, list[dict]]:
        """Graph edges of `name` for one relationship field, in the entry dict shape."""
        graph = getattr(self, "entity_graph", None)
        if not graph:
            return {}
        out: dict[str, list[dict]] = {}
        for rel in graph.get_relationships_for(
            desc.entity_type, name, field_name=field, min_importance=min_importance
        ):
            target = rel.target_id.split(":", 1)[1] if ":" in rel.target_id else rel.target_id
            out.setdefault(target, []).append(self._relationship_payload(rel))
        return out

    def _assemble_cast_entries(
        self, desc, base_names, unified_scores, entries
    ) -> tuple[dict, list[str]]:
        """Assemble one cast subject's entries from its scene anchors and graph scores.

        Pipeline: scene/mentioned base names -> one-hop expansion through the
        important edges of the declared enrich fields -> graph-scored extras ->
        declared cap -> per-field graph enrichment (threshold) plus scene-peer
        edges (any importance). Returns ({"entries": ...}, selected_names).
        """
        threshold = desc.importance_threshold
        enrich = list(desc.enrich_fields)
        cap = desc.cap
        ordered = list(dict.fromkeys(n for n in base_names if n))
        expanded = set(ordered)

        queue = list(ordered)
        while queue:
            name = queue.pop(0)
            for field in enrich:
                for target in self._graph_field_relationships(desc, name, field, threshold):
                    if target in entries and target not in expanded:
                        expanded.add(target)
                        ordered.append(target)
                        queue.append(target)

        for name in unified_scores:
            if name not in expanded:
                expanded.add(name)
                ordered.append(name)

        ordered = [n for n in ordered if n in entries]
        if cap is not None and len(ordered) > cap:
            ordered = ordered[:cap]

        peers = set(ordered)
        assembled: dict[str, dict] = {}
        for name in ordered:
            entry = copy.deepcopy(entries.get(name, {}))
            if not isinstance(entry, dict):
                entry = {}
            for field in enrich:
                merged = dict(entry.get(field)) if isinstance(entry.get(field), dict) else {}
                merged.update(self._graph_field_relationships(desc, name, field, threshold))
                peer_rels = {
                    target: payload
                    for target, payload in self._graph_field_relationships(desc, name, field, 0).items()
                    if target in peers and target not in merged
                }
                if peer_rels:
                    merged.update(peer_rels)
                if merged:
                    entry[field] = merged
            assembled[name] = entry
        return {"entries": assembled}, ordered

    def _get_all_relevant_character_relationships(
        self,
        scene_characters: list[str],
        importance_threshold: int = 75,
        correlation_threshold: int = 0,
    ) -> dict[str, dict]:
        """Get all relevant relationships for characters, including both important and scene-based relationships."""
        result = {}
        processed_chars = []
        characters_data = self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character")

        # First pass: Get important relationships for all characters
        for char_name in scene_characters:
            if char_name in characters_data:
                char_data = copy.deepcopy(characters_data[char_name])  # Deep copy to avoid modifying original

                # Get important relationships
                if hasattr(self, 'entity_graph') and self.entity_graph:
                    graph_rels = self.entity_graph.get_important_relationships(char_name, importance_threshold)
                    # Milestone rows (field_name='milestones') are EVENT links,
                    # not person-to-person relationships; rendering them under a
                    # "Relationships ---" label mislabels scene titles as bonds.
                    graph_rels = [r for r in (graph_rels or [])
                                  if getattr(r, 'field_name', 'relationships') == 'relationships']
                    if graph_rels:
                        important_rels = {}
                        for rel in graph_rels:
                            target = rel.target_id
                            normalized_target = target.split(":", 1)[1] if ":" in target else target
                            if normalized_target not in important_rels:
                                important_rels[normalized_target] = []
                            important_rels[normalized_target].append({
                                "relation": rel.relation,
                                "status": rel.status,
                                "aliases": rel.aliases,
                                "events": rel.events,
                                "importance": {
                                    "score": rel.importance,
                                    "reason": rel.importance_reason,
                                    "faction": rel.faction
                                }
                            })
                    else:
                        important_rels = self._get_character_important_relationships(char_name, importance_threshold)
                else:
                    important_rels = self._get_character_important_relationships(char_name, importance_threshold)

                char_rels = self._get_field_value(char_data, "Character", "relationships")
                if not char_rels:
                    char_rels = {}
                # Create new dict instead of updating in place
                new_char_rels = dict(char_rels)
                new_char_rels.update(important_rels)
                char_data["relationships"] = new_char_rels

                # Attach the milestone/event links that were just filtered out
                # of relationships as their OWN field so character_list can
                # render them under a truthful label.
                if not char_data.get("relevant_milestones"):
                    ms: list[dict] = []
                    if hasattr(self, 'entity_graph') and self.entity_graph:
                        try:
                            ms = self.entity_graph.get_character_milestones(
                                char_name, min_importance=importance_threshold
                            ) or []
                        except Exception:
                            ms = []
                    char_data["relevant_milestones"] = ms[:6]
                result[char_name] = char_data

                for related_char in important_rels:
                    if related_char in characters_data and related_char not in scene_characters:
                        scene_characters.append(related_char)

        for char1 in scene_characters:
            for char2 in scene_characters:
                if char1 != char2 and char1 in result:
                    scene_rels = self._get_character_scene_relationships(char1, char2, correlation_threshold)

                    result_rels = self._get_field_value(result[char1], "Character", "relationships")
                    if scene_rels and char2 not in (result_rels or {}):
                        if not result_rels:
                            result_rels = {}
                        result_rels.update(scene_rels)
                        result[char1]["relationships"] = result_rels

        return {"entries": result}

    def _get_character_group_status(
        self,
        char_name: str,
        current_scene: dict,
        importance_threshold: int = 75,
    ) -> dict[str, dict]:
        """Get a character's group statuses meeting Condition A (high importance) OR Condition B (in current scene).

        Args:
            char_name: Name of the character
            current_scene: Current scene data for scene matching
            importance_threshold: Minimum importance score for Condition A

        Returns:
            Dict of status_name -> status_data
        """
        characters_data = self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character")
        if char_name not in characters_data:
            return {}

        char_data = characters_data[char_name]
        group_status = self._get_field_value(char_data, "Character", "group_status")
        if not group_status:
            return {}

        result = {}
        current_scene_what = current_scene.get("what", "") if current_scene else ""
        current_scene_characters = []
        if current_scene and "who" in current_scene.get("now", {}):
            current_scene_characters = [
                c["name"] for c in current_scene["now"]["who"].get("characters", [])
            ]

        for status_name, status_data in group_status.items():
            include_status = False

            importance_score = self._get_importance(status_data, "Character", "group_status")

            if importance_score >= importance_threshold:
                include_status = True
            elif status_name in current_scene_characters or re.search(status_name, current_scene_what, re.IGNORECASE):
                include_status = True
            else:
                events = self._get_field_value(status_data, "Character", "events", [])
                if events:
                    for event_name in events:
                        pattern = _pattern_or_none(event_name)
                        if pattern and re.search(pattern, current_scene_what, re.IGNORECASE):
                            include_status = True
                            break

            if include_status:
                result[status_name] = status_data

        return result

    def _get_character_milestones(
        self,
        char_name: str,
        current_scene: dict,
        importance_threshold: int = 75,
    ) -> list[dict]:
        """Get a character's milestones meeting Condition A (high importance) OR Condition B (in current scene).

        Args:
            char_name: Name of the character
            current_scene: Current scene data for scene matching
            importance_threshold: Minimum importance score for Condition A

        Returns:
            List of milestone dicts
        """
        characters_data = self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character")
        if char_name not in characters_data:
            return []

        char_data = characters_data[char_name]
        milestones = self._get_field_value(char_data, "Character", "milestones", [])

        if not milestones:
            return []

        result = []
        current_scene_number = current_scene.get("_scene_number") if current_scene else None
        current_scene_what = current_scene.get("what", "") if current_scene else ""

        for milestone in milestones:
            include_milestone = False

            importance_score = self._get_importance(milestone, "Character", "milestones")

            if importance_score >= importance_threshold:
                include_milestone = True
            elif current_scene_number:
                milestone_scenes = self._get_field_value(milestone, "Character", "scenes", [])
                if current_scene_number in milestone_scenes:
                    include_milestone = True

            if not include_milestone:
                milestone_title = _pattern_or_none(
                    self._get_field_value(milestone, "Character", "title", ""))
                if milestone_title and re.search(milestone_title, current_scene_what, re.IGNORECASE):
                    include_milestone = True

            if include_milestone:
                result.append(milestone)

        return result

    def _get_character_milestones_from_graph(
        self,
        char_name: str,
        importance_threshold: int = 75,
        current_scene: int | None = None
    ) -> list[dict]:
        """Get character milestones from entity graph with schema-driven filtering.

        This method uses the entity graph instead of hardcoded JSON access,
        leveraging the schema's relationship_format for field resolution.

        Args:
            char_name: Name of the character
            importance_threshold: Minimum importance score
            current_scene: Optional scene number for filtering

        Returns:
            List of milestone dicts from graph
        """
        if not hasattr(self, 'entity_graph') or not self.entity_graph:
            return []

        return self.entity_graph.get_character_milestones(
            char_name,
            importance_threshold=importance_threshold,
            current_scene=current_scene
        )

    def _get_character_group_status_from_graph(
        self,
        char_name: str,
        importance_threshold: int = 75,
        current_scene: int | None = None
    ) -> dict:
        """Get character group status from entity graph with schema-driven filtering.

        Args:
            char_name: Name of the character
            importance_threshold: Minimum importance score
            current_scene: Optional scene number for filtering

        Returns:
            Dict mapping group name to status data from graph
        """
        if not hasattr(self, 'entity_graph') or not self.entity_graph:
            return {}

        relationships = self.entity_graph.get_relationships_by_field(
            char_name,
            field_name="group_status",
            min_importance=importance_threshold,
            current_scene=current_scene
        )

        result = {}
        for r in relationships:
            group_name = r.target_id.split(":", 1)[1] if ":" in r.target_id else r.target_id
            result[group_name] = {
                "position": [r.relation],
                "importance": {"score": r.importance, "reason": r.importance_reason, "faction": r.faction},
            }

        return result

    def _get_all_relevant_status_and_milestones(
        self,
        initial_characters: list[str],
        all_groups: dict[str, dict],
        all_characters: dict[str, dict],
        all_events: dict[str, dict],
        current_scene: dict,
        importance_threshold: int = 75,
        max_depth: int = 10,
    ) -> tuple[dict[str, dict], dict[str, list[dict]]]:
        """Get all relevant statuses and milestones using unified entity aggregation.

        Uses _unified_entity_aggregation to get the complete pool of relevant
        characters and groups, then extracts statuses and milestones from that pool.

        Args:
            initial_characters: Initial list of characters in the scene
            all_groups: Full groups data dict
            all_characters: Full characters data dict
            all_events: Full events data dict
            current_scene: Current scene data
            importance_threshold: Minimum importance score
            max_depth: Maximum recursion depth

        Returns:
            Tuple of (character_status dict, character_milestones dict)
        """
        initial_entities = {"character": set(initial_characters)}

        relevant = self._unified_entity_aggregation(
            initial_entities,
            importance_threshold=importance_threshold,
            max_depth=max_depth,
        )

        char_key = "character"
        relevant_chars = relevant.get(char_key, {}).keys()
        characters_data = self._get_entries(all_characters, "Character")

        result_status = {}
        result_milestones = {}

        for char_name in relevant_chars:
            if char_name not in characters_data:
                continue

            current_scene_number = current_scene.get("_scene_number") if current_scene else None
            group_status = self._get_character_group_status_from_graph(
                char_name,
                importance_threshold=importance_threshold,
                current_scene=current_scene_number
            )
            if not group_status:
                group_status = self._get_character_group_status(char_name, current_scene, importance_threshold)
            if group_status:
                result_status[char_name] = group_status

            milestones = self._get_character_milestones_from_graph(
                char_name,
                importance_threshold=importance_threshold,
                current_scene=current_scene_number
            )
            if not milestones:
                milestones = self._get_character_milestones(char_name, current_scene, importance_threshold)
            if milestones:
                result_milestones[char_name] = milestones

        return result_status, result_milestones

