"""
Entity Graph for structured relationship tracking.

Provides a graph-based representation of story entities (characters, groups, events, etc.)
and their relationships. Designed to be extensible for schema-driven configuration.
"""


from ...utils.helpers import _DEBUG, _RESET
from .decay_config import DecayConfig
from .entity_graph_types import (
    PATH_CAP_PER_RECORD,
    TOTAL_PATH_CAP,
    EdgeRef,
    EntityNode,
    EntityPath,
    PathRecord,
    Relationship,
    _trim_path_record,
)
from ...utils.log import log


class EntityGraphQueryMixin:
    def get_node(self, node_id: str) -> EntityNode | None:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_nodes_by_type(self, node_type: str) -> list[EntityNode]:
        """Get all nodes of a specific type."""
        return [node for node in self.nodes.values() if node.type == node_type]

    def get_character_relationships(self, character_name: str, min_importance: int = 0) -> list[Relationship]:
        """
        Get all relationships for a character.

        Args:
            character_name: Name of the character
            min_importance: Minimum importance score to include (default: 0)

        Returns:
            List of Relationship objects
        """
        character_id = f"character:{character_name}"
        return [
            r for r in self.relationships
            if r.source_id == character_id and r.importance >= min_importance
        ]

    def get_relationships_for(
        self,
        entity_type: str,
        name: str,
        field_name: str | None = None,
        min_importance: int = 0,
    ) -> list[Relationship]:
        """Outgoing relationships of an entity of any type, optionally by field."""
        source_id = f"{entity_type}:{name}"
        return [
            r for r in self.relationships
            if r.source_id == source_id
            and (field_name is None or r.field_name == field_name)
            and r.importance >= min_importance
        ]

    def get_pair_relationship(
        self,
        entity_type: str,
        name1: str,
        name2: str,
        field_name: str | None = None,
    ) -> Relationship | None:
        """Outgoing edge name1 -> name2 between two entities of the same type."""
        source_id = f"{entity_type}:{name1}"
        target_id = f"{entity_type}:{name2}"
        for r in self.relationships:
            if r.source_id == source_id and r.target_id == target_id:
                if field_name is None or r.field_name == field_name:
                    return r
        return None

    def get_important_relationships(self, character_name: str, threshold: int = 75) -> list[Relationship]:
        """Get important relationships for a character (importance >= threshold)."""
        return self.get_character_relationships(character_name, min_importance=threshold)

    def get_relationships_by_field(
        self,
        character_name: str,
        field_name: str,
        min_importance: int = 0,
        current_scene: int | None = None
    ) -> list[Relationship]:
        """Get relationships for a character filtered by field_name (e.g., 'group_status', 'relationships').

        Args:
            character_name: Name of the character
            field_name: Field name to filter by (e.g., "group_status", "relationships", "milestones")
            min_importance: Minimum importance score
            current_scene: Optional scene number for filtering

        Returns:
            List of Relationship objects matching the criteria
        """
        character_id = f"character:{character_name}"
        results = []

        for r in self.relationships:
            if r.source_id != character_id:
                continue
            if r.field_name != field_name:
                continue
            if r.importance < min_importance:
                continue
            if current_scene is not None and r.scenes:
                if current_scene not in r.scenes:
                    continue
            results.append(r)

        return results

    def get_scene_characters(self, scene_name: str) -> list[str]:
        """Get all characters in a scene."""
        return self.get_entities_involved_in_event(scene_name)

    def get_groups_for_character(self, character_name: str) -> list[str]:
        """
        Get all groups a character belongs to.

        Args:
            character_name: Name of the character

        Returns:
            List of group names the character is a member of
        """
        character_id = f"character:{character_name}"
        groups = []
        for r in self.relationships:
            if r.target_id == character_id and r.relation == "member":
                # Extract display name from namespaced ID
                group_name = r.source_id.split(":", 1)[1] if ":" in r.source_id else r.source_id
                groups.append(group_name)
        return groups

    def get_groups_for_characters(self, character_names: list[str]) -> dict[str, list[str]]:
        """
        Get groups for multiple characters.

        Args:
            character_names: List of character names

        Returns:
            Dict mapping character names to their groups
        """
        result = {}
        for char_name in character_names:
            groups = self.get_groups_for_character(char_name)
            if groups:
                result[char_name] = groups
        return result

    def get_relevant_groups(self, character_names: list[str], context: str = "") -> list[str]:
        """
        Get groups relevant to the given characters.

        Args:
            character_names: List of character names in the scene
            context: Optional context string (for future text-based matching)

        Returns:
            List of relevant group names
        """
        relevant = set()
        for char_name in character_names:
            groups = self.get_groups_for_character(char_name)
            relevant.update(groups)
        return list(relevant)

    def get_events_for_character(self, character_name: str) -> list[str]:
        """
        Get all events a character is involved in.

        Args:
            character_name: Name of the character

        Returns:
            List of event names the character is involved in
        """
        character_id = f"character:{character_name}"
        events = set()
        # Get events from relationship metadata
        for r in self.relationships:
            if r.source_id == character_id:
                events.update(r.events)
        # Get events where character is a participant
        for r in self.relationships:
            if r.target_id == character_id and r.relation == "participant":
                # Extract display name from namespaced ID
                event_name = r.source_id.split(":", 1)[1] if ":" in r.source_id else r.source_id
                events.add(event_name)
        return list(events)

    def get_character_milestones(
        self,
        character_name: str,
        importance_threshold: int = 0,
        current_scene: int | None = None
    ) -> list[dict]:
        """
        Get milestones for a character filtered by importance and/or scene.

        Args:
            character_name: Name of the character
            importance_threshold: Minimum importance score (0-100)
            current_scene: Optional scene number to filter by

        Returns:
            List of milestone dicts with name, importance, scenes
        """
        character_id = f"character:{character_name}"
        milestones = []

        for r in self.relationships:
            if r.source_id == character_id and r.field_name == "milestones":
                if r.importance < importance_threshold:
                    continue
                if current_scene is not None and r.scenes:
                    if current_scene not in r.scenes:
                        continue
                target_name = r.target_id.split(":", 1)[1] if ":" in r.target_id else r.target_id
                milestones.append({
                    "title": target_name,
                    "importance": r.importance,
                    "importance_reason": r.importance_reason,
                    "faction": r.faction,
                    "scenes": r.scenes
                })

        return milestones

    def get_relevant_events(
        self,
        character_names: list[str],
        group_names: list[str] | None = None,
        context: str = "",
        current_scene: int | None = None
    ) -> list[str]:
        """
        Get events relevant to the given characters and groups.

        Args:
            character_names: List of character names
            group_names: Optional list of group names
            context: Optional context string (for future text-based matching)
            current_scene: Optional scene number to filter by

        Returns:
            List of relevant event/scene names
        """
        relevant = set()

        for char_name in character_names:
            character_id = f"character:{char_name}"
            for r in self.relationships:
                if r.source_id == character_id or r.target_id == character_id:
                    if current_scene is not None and r.scenes:
                        if current_scene not in r.scenes:
                            continue
                    relevant.update(r.events)
                    for rel_id in (r.source_id, r.target_id):
                        if rel_id != character_id and (rel_id.startswith("event:") or rel_id.startswith("scene:") or rel_id.startswith("offscreen:") or rel_id.startswith("beat:") or rel_id.startswith("chapter:") or rel_id.startswith("arc:")):
                            event_or_scene_name = rel_id.split(":", 1)[1] if ":" in rel_id else rel_id
                            relevant.add(event_or_scene_name)

        if group_names:
            for group_name in group_names:
                group_id = f"group:{group_name}"
                node = self.get_node(group_id)
                if node and node.type == "group":
                    events = node.data.get("events", [])
                    relevant.update(events)

        return list(relevant)

    def get_scene_for_characters(self, character_names: list[str]) -> str | None:
        """
        Try to determine which scene the given characters are in.

        This is a placeholder - would need scene->character mapping in node data.

        Args:
            character_names: List of character names

        Returns:
            Scene name if determinable, None otherwise
        """
        # Could be enhanced to track which characters are in which scene
        # For now, return None
        return None

    def get_group_members(self, group_name: str) -> list[str]:
        """Get all members of a group."""
        group_id = f"group:{group_name}"
        node = self.get_node(group_id)
        if node and node.type == "group":
            members = node.relationships.get("members", [])
            if not members:
                members = list(node.relationships.get("characters", {}).keys())
            return members
        return []

    def get_bidirectional_relationship(self, entity1: str, entity2: str) -> dict[str, Relationship]:
        """
        Get relationships between two entities in both directions.

        Returns:
            Dict with "forward" and "backward" Relationship objects
        """
        # Convert to namespaced IDs (assume characters for now)
        entity1_id = f"character:{entity1}"
        entity2_id = f"character:{entity2}"

        result = {"forward": None, "backward": None}

        for r in self.relationships:
            if r.source_id == entity1_id and r.target_id == entity2_id:
                result["forward"] = r
            elif r.source_id == entity2_id and r.target_id == entity1_id:
                result["backward"] = r

        return result

    def get_edge(
        self,
        source_id: str,
        target_id: str,
        field_name: str | None = None,
    ) -> Relationship | None:
        best = None
        for rel in self.relationships:
            if rel.source_id == source_id and rel.target_id == target_id:
                if field_name is None or rel.field_name == field_name:
                    if best is None or rel.importance > best.importance:
                        best = rel
        return best

    def get_bidirectional_importance(self, entity1: str, entity2: str) -> int:
        """
        Get combined importance score for bidirectional relationship.

        If both entities know each other, returns the sum of both importance scores.
        If only one knows the other, returns that single score.

        Args:
            entity1: First entity ID
            entity2: Second entity ID

        Returns:
            Combined importance score (0-200), or single direction importance if unidirectional
        """
        bidir = self.get_bidirectional_relationship(entity1, entity2)

        forward_imp = bidir["forward"].importance if bidir["forward"] else 0
        backward_imp = bidir["backward"].importance if bidir["backward"] else 0

        if forward_imp > 0 and backward_imp > 0:
            return forward_imp + backward_imp
        elif forward_imp > 0:
            return forward_imp
        elif backward_imp > 0:
            return backward_imp
        return 0

    def get_entities_involved_in_event(self, event_name: str) -> list[str]:
        """Get all entities involved in an event."""
        for prefix in ["event:", "scene:", "offscreen:", "beat:", "chapter:", "arc:"]:
            event_id = f"{prefix}{event_name}"
            node = self.get_node(event_id)
            if node:
                participants = node.data.get("participants", [])
                if participants:
                    if isinstance(participants, dict):
                        return list(participants.keys())
                    elif isinstance(participants, list):
                        return participants
                participant_ids = []
                for r in self.relationships:
                    if r.source_id == event_id and r.relation == "participant":
                        participant_name = r.target_id.split(":", 1)[1] if ":" in r.target_id else r.target_id
                        participant_ids.append(participant_name)
                return participant_ids
        return []

    def get_relationship_summary(self, character_name: str, max_relationships: int = 5, threshold: int = 50) -> list[dict]:
        """
        Get a brief summary of a character's important relationships for context inclusion.

        Returns a simple list of relationships suitable for always including in context
        without granular details.

        Args:
            character_name: Name of the character
            max_relationships: Maximum number of relationships to include (default: 5)
            threshold: Minimum importance score (default: 50)

        Returns:
            List of dicts with basic relationship info: {target, relation, importance}
        """
        relationships = self.get_important_relationships(character_name, threshold=threshold)

        # Sort by importance and take top N
        sorted_rels = sorted(relationships, key=lambda r: r.importance, reverse=True)[:max_relationships]

        return [
            {
                "target": r.target_id.split(":", 1)[1] if ":" in r.target_id else r.target_id,
                "relation": r.relation,
                "status": r.status,
                "importance": r.importance
            }
            for r in sorted_rels
        ]

    def get_all_important_relationships_for_characters(self, character_names: list[str], threshold: int = 50) -> dict[str, list[dict]]:
        """
        Get important relationships for multiple characters.

        Args:
            character_names: List of character names
            threshold: Minimum importance score (default: 50)

        Returns:
            Dict mapping character names to their important relationships
        """
        result = {}
        for char_name in character_names:
            char_id = f"character:{char_name}"
            if char_id in self.nodes:
                result[char_name] = self.get_relationship_summary(char_name, threshold=threshold)
        return result

    def build_adjacency(self):
        """Build adjacency dict from relationships list for O(1) traversal."""
        self.adjacency = {}
        for rel in self.relationships:
            source_type = rel.source_id.split(":")[0] if ":" in rel.source_id else "unknown"
            target_type = rel.target_id.split(":")[0] if ":" in rel.target_id else "unknown"

            if source_type not in self.adjacency:
                self.adjacency[source_type] = {}
            if target_type not in self.adjacency[source_type]:
                self.adjacency[source_type][target_type] = set()
            self.adjacency[source_type][target_type].add(rel.target_id)

        self.adjacency_built = True
        log.info(f"{_DEBUG}Built adjacency: {len(self.adjacency)} source types{_RESET}")

    def get_neighbors(
        self,
        entity_name: str,
        entity_type: str,
        target_type: str | None = None,
        field_name: str | None = None,
        min_importance: int = 0,
        direction: str = "outgoing"
    ):
        """Get neighboring entity names through relationships.

        Args:
            entity_name: Name of the entity
            entity_type: Type of entity (character, group, event)
            target_type: Optional target type to filter by
            field_name: Optional field name to filter by (relationships, group_status, etc.)
            min_importance: Minimum importance score
            direction: "outgoing", "incoming", or "both"

        Returns:
            List of neighboring entity names (without type prefix)
        """
        entity_id = f"{entity_type}:{entity_name}"
        result = []

        for rel in self.relationships:
            include = False
            matched_from_outgoing = False

            if direction in ("outgoing", "both"):
                if rel.source_id == entity_id:
                    include = True
                    matched_from_outgoing = True
                    if target_type and not rel.target_id.startswith(target_type + ":"):
                        include = False
                    if field_name and rel.field_name != field_name:
                        include = False
                    if min_importance and rel.importance < min_importance:
                        include = False

            if direction in ("incoming", "both") and not include:
                if rel.target_id == entity_id:
                    include = True
                    matched_from_outgoing = False
                    if target_type and not rel.source_id.startswith(target_type + ":"):
                        include = False
                    if field_name and rel.field_name != field_name:
                        include = False
                    if min_importance and rel.importance < min_importance:
                        include = False

            if include:
                target = rel.target_id if matched_from_outgoing else rel.source_id
                target_clean = target.split(":", 1)[1] if ":" in target else target
                if target_clean not in result:
                    result.append(target_clean)

        return result

    def get_neighbors_decayed(
        self,
        entity_name: str,
        entity_type: str,
        source_relevance: float = 100.0,
        target_type: str | None = None,
        field_name: str | None = None,
        min_importance: int = 0,
        decay_config: DecayConfig | None = None,
        direction: str = "outgoing",
    ) -> list[dict]:
        entity_id = f"{entity_type}:{entity_name}"
        if decay_config is None:
            decay_config = DecayConfig()
        result = []

        for rel in self.relationships:
            include = False
            matched_from_outgoing = False

            if direction in ("outgoing", "both"):
                if rel.source_id == entity_id:
                    include = True
                    matched_from_outgoing = True
                    if target_type and not rel.target_id.startswith(target_type + ":"):
                        include = False
                    if field_name and rel.field_name != field_name:
                        include = False

            if direction in ("incoming", "both") and not include:
                if rel.target_id == entity_id:
                    include = True
                    matched_from_outgoing = False
                    if target_type and not rel.source_id.startswith(target_type + ":"):
                        include = False
                    if field_name and rel.field_name != field_name:
                        include = False

            if include:
                edge_imp = rel.importance
                if edge_imp < min_importance:
                    continue
                effective_imp = edge_imp
                target = rel.target_id if matched_from_outgoing else rel.source_id
                target_clean = target.split(":", 1)[1] if ":" in target else target
                result.append({
                    "name": target_clean,
                    "entity_type": target.split(":")[0] if ":" in target else entity_type,
                    "importance": edge_imp,
                    "effective_importance": effective_imp,
                    "relation": rel.relation,
                    "faction": rel.faction,
                    "field_name": rel.field_name,
                    "path_min": edge_imp,
                    "edges": [EdgeRef(
                        target_id=target,
                        importance=edge_imp,
                        relation=rel.relation,
                        faction=rel.faction,
                    )],
                    "source_entity_id": entity_id,
                })

        return result

    def query(
        self,
        source_entity: str | None = None,
        source_type: str | None = None,
        target_type: str | None = None,
        field_name: str | None = None,
        min_importance: int = 0,
        max_importance: int = 100,
        current_scene: int | None = None,
        direction: str = "outgoing",
    ) -> list[Relationship]:
        """Unified query method for graph traversal and filtering.

        This method provides a generic interface to query relationships with
        various filters, replacing multiple specialized get_* methods.

        Args:
            source_entity: Name of source entity (e.g., "John Jones")
            source_type: Type of source entity ("character", "group", "event", "scene")
            target_type: Optional target type to filter by ("character", "group", "event")
            field_name: Optional field name to filter by ("relationships", "group_status", "milestones")
            min_importance: Minimum importance score (inclusive)
            max_importance: Maximum importance score (inclusive)
            current_scene: Optional scene number to filter relationships by scene presence
            direction: "outgoing", "incoming", or "both"

        Returns:
            List of Relationship objects matching all criteria

        Examples:
            # Get all character milestones with importance >= 75
            graph.query(source_entity="John", source_type="character", field_name="milestones", min_importance=75)

            # Get group status for character in scene 5
            graph.query(source_entity="John", source_type="character", target_type="group", field_name="group_status", current_scene=5)

            # Get all events a character is involved in
            graph.query(source_entity="John", source_type="character", target_type="event")
        """
        results = []

        for rel in self.relationships:
            source_id = rel.source_id
            target_id = rel.target_id

            source_parts = source_id.split(":", 1) if ":" in source_id else ["", source_id]
            source_prefix = source_parts[0]
            source_name = source_parts[1] if len(source_parts) > 1 else source_id

            target_parts = target_id.split(":", 1) if ":" in target_id else ["", target_id]
            target_prefix = target_parts[0]
            target_name = target_parts[1] if len(target_parts) > 1 else target_id

            field_match = True
            if field_name:
                field_match = rel.field_name == field_name

            importance_match = min_importance <= rel.importance <= max_importance

            scene_match = True
            if current_scene is not None and rel.scenes:
                scene_match = current_scene in rel.scenes

            def _type_match(prefix, tt):
                if not tt:
                    return True
                if isinstance(tt, list):
                    return prefix in tt
                return prefix == tt.lower()

            if direction == "outgoing":
                source_match = source_name == source_entity if source_entity else True
                type_match = _type_match(source_prefix, source_type)
                target_type_match = _type_match(target_prefix, target_type)
            elif direction == "incoming":
                source_match = target_name == source_entity if source_entity else True
                type_match = _type_match(target_prefix, source_type)
                target_type_match = _type_match(source_prefix, target_type)
            else:
                source_match = (source_name == source_entity if source_entity else True) or (target_name == source_entity if source_entity else True)
                type_match = _type_match(source_prefix, source_type) or _type_match(target_prefix, source_type)
                target_type_match = _type_match(target_prefix, target_type) or _type_match(source_prefix, target_type)

            if source_match and type_match and target_type_match and field_match and importance_match and scene_match:
                results.append(rel)

        return results

    def query_names(
        self,
        source_entity: str | None = None,
        source_type: str | None = None,
        target_type: str | None = None,
        field_name: str | None = None,
        min_importance: int = 0,
        max_importance: int = 100,
        current_scene: int | None = None,
        direction: str = "outgoing",
    ) -> list[str]:  # Unused
        """Query and return just target entity names (convenience wrapper).

        Args:
            Same as query()

        Returns:
            List of target entity names (without type prefix)
        """
        relationships = self.query(
            source_entity=source_entity,
            source_type=source_type,
            target_type=target_type,
            field_name=field_name,
            min_importance=min_importance,
            max_importance=max_importance,
            current_scene=current_scene,
            direction=direction,
        )

        names = []
        for rel in relationships:
            target_id = rel.target_id
            if ":" in target_id:
                target_name = target_id.split(":", 1)[1]
            else:
                target_name = target_id
            if target_name not in names:
                names.append(target_name)

        return names

    def traverse_graph(
        self,
        initial_entities: dict[str, set[str]],
        field_map: dict[str, dict[str, list[dict]]] | None = None,
        min_importance: int = 75,
        max_depth: int = 10,
    ) -> dict[str, set[str]]:
        """Traverse graph from initial entities, returning all discovered entities by type.

        Args:
            initial_entities: Dict of entity_type -> set of entity names
                e.g., {"character": {"John", "Amy"}, "group": {"Rebel Force"}}
            field_map: Optional relationship map (source_type -> {field_name: [{target_type, direction}]})
                If None, derived from schema_classes
            min_importance: Minimum importance score for filtering
            max_depth: Maximum traversal depth

        Returns:
            Dict of entity_type -> set of discovered entity names
        """
        if field_map is None:
            field_map = self.get_schema_relationship_map()

        # Initialize relevant with all entity types from field_map and initial_entities
        all_entity_types = set(field_map.keys()) | set(initial_entities.keys())
        for _fc in field_map.values():
            for _entries in _fc.values():
                for _entry in _entries:
                    all_entity_types.add(_entry["target_type"])
        relevant: dict[str, set[str]] = {etype: set() for etype in all_entity_types}

        for etype, names in initial_entities.items():
            relevant[etype].update(names)

        visited: dict[str, set[str]] = {etype: set() for etype in all_entity_types}

        for depth in range(max_depth):
            new_entities = False

            for source_type in list(relevant.keys()):
                source_names = relevant.get(source_type, set())
                if not source_names:
                    continue

                field_config = field_map.get(source_type, {})
                if not field_config:
                    continue

                for source_name in list(source_names):
                    if source_name in visited.get(source_type, set()):
                        continue
                    visited[source_type].add(source_name)

                    for field_name, entries in field_config.items():
                        for entry in entries:
                            target_type = entry["target_type"]
                            neighbors = self.get_neighbors(
                                source_name, source_type,
                                target_type=target_type,
                                field_name=field_name if field_name != "_self" else None,
                                min_importance=min_importance,
                                direction=entry["direction"],
                            )

                            for neighbor in neighbors:
                                # Ensure target_type exists in relevant dict
                                if target_type not in relevant:
                                    relevant[target_type] = set()
                                if target_type not in visited:
                                    visited[target_type] = set()

                                if neighbor not in relevant[target_type]:
                                    relevant[target_type].add(neighbor)
                                    new_entities = True

            if not new_entities and depth > 0:
                break

        return relevant

    def traverse_graph_detailed(
        self,
        initial_entities: dict[str, set[str]],
        initial_relevance: dict[str, float] | None = None,
        field_map: dict[str, dict[str, list[dict]]] | None = None,
        decay_config: 'DecayConfig | None' = None,
    ) -> tuple[dict[str, dict[str, float]], dict[str, PathRecord]]:
        if decay_config is None:
            from .decay_config import DecayConfig
            decay_config = DecayConfig()
        if field_map is None:
            field_map = self.get_schema_relationship_map()

        all_entity_types = set(field_map.keys()) | set(initial_entities.keys())
        for _fc in field_map.values():
            for _entries in _fc.values():
                for _entry in _entries:
                    all_entity_types.add(_entry["target_type"])
        max_depth = decay_config.max_depth
        min_importance = decay_config.broad_threshold

        relevant: dict[str, set[str]] = {etype: set() for etype in all_entity_types}
        for etype, names in initial_entities.items():
            relevant[etype].update(names)

        visited: dict[str, set[str]] = {etype: set() for etype in all_entity_types}
        path_records: dict[str, PathRecord] = {}
        total_paths = 0

        for depth in range(max_depth):
            new_entities = False

            for source_type in list(relevant.keys()):
                source_names = relevant.get(source_type, set())
                if not source_names:
                    continue

                field_config = field_map.get(source_type, {})
                if not field_config:
                    continue

                for source_name in list(source_names):
                    if source_name in visited.get(source_type, set()):
                        continue
                    visited[source_type].add(source_name)

                    for field_name, entries in field_config.items():
                        for entry in entries:
                            target_type = entry["target_type"]
                            neighbors = self.get_neighbors_decayed(
                                source_name, source_type,
                                target_type=target_type,
                                field_name=field_name if field_name != "_self" else None,
                                min_importance=min_importance,
                                decay_config=decay_config,
                                direction=entry["direction"],
                            )

                        for nbr in neighbors:
                            nbr_name = nbr["name"]
                            if target_type not in relevant:
                                relevant[target_type] = set()
                            if target_type not in visited:
                                visited[target_type] = set()

                            effective = nbr["effective_importance"]
                            nbr_entity_type = nbr.get("entity_type", target_type)
                            nbr_id = f"{nbr_entity_type}:{nbr_name}"
                            source_id = nbr["source_entity_id"]

                            previous_paths: list[EntityPath] = []
                            source_record = path_records.get(f"{source_type}:{source_name}")
                            if source_record is not None:
                                previous_paths = source_record.paths
                            if len(previous_paths) > PATH_CAP_PER_RECORD:
                                previous_paths = sorted(
                                    previous_paths,
                                    key=lambda p: p.effective_imp,
                                    reverse=True,
                                )[:PATH_CAP_PER_RECORD]

                            if previous_paths:
                                for prev_path in previous_paths:
                                    combined_edges = prev_path.edges + nbr["edges"]
                                    combined_path_min = min(prev_path.path_min, nbr["path_min"])
                                    combined_depth = prev_path.depth + 1
                                    combined_alpha = (combined_path_min / 100.0) ** decay_config.decay_exponent
                                    combined_effective = combined_path_min * (combined_alpha ** (combined_depth - 1))
                                    path_obj = EntityPath(
                                        edges=combined_edges,
                                        path_min=combined_path_min,
                                        depth=prev_path.depth + 1,
                                        source_entity_id=prev_path.source_entity_id,
                                        effective_imp=combined_effective,
                                    )

                                    if nbr_id not in path_records:
                                        path_records[nbr_id] = PathRecord(
                                            name=nbr_name,
                                            entity_type=nbr_entity_type,
                                            paths=[],
                                            best_effective=combined_effective,
                                            source_ids=set(),
                                        )

                                    record = path_records[nbr_id]
                                    if combined_effective > record.best_effective:
                                        record.best_effective = combined_effective
                                    if total_paths >= TOTAL_PATH_CAP:
                                        continue
                                    record.paths.append(path_obj)
                                    record.source_ids.add(source_id)
                                    total_paths += 1
                                    _trim_path_record(record)
                            else:
                                path_obj = EntityPath(
                                    edges=nbr["edges"],
                                    path_min=nbr["path_min"],
                                    depth=depth + 1,
                                    source_entity_id=source_id,
                                    effective_imp=effective,
                                )

                                if nbr_id not in path_records:
                                    path_records[nbr_id] = PathRecord(
                                        name=nbr_name,
                                        entity_type=nbr_entity_type,
                                        paths=[],
                                        best_effective=effective,
                                        source_ids=set(),
                                    )

                                record = path_records[nbr_id]
                                if effective > record.best_effective:
                                    record.best_effective = effective
                                if total_paths >= TOTAL_PATH_CAP:
                                    continue
                                record.paths.append(path_obj)
                                record.source_ids.add(source_id)
                                total_paths += 1
                                _trim_path_record(record)

                            if nbr_name not in relevant[target_type]:
                                relevant[target_type].add(nbr_name)
                                new_entities = True

            if not new_entities and depth > 0:
                break

        scoring: dict[str, dict[str, float]] = {}
        for etype in all_entity_types:
            scored = {}
            for name in relevant.get(etype, set()):
                record = path_records.get(f"{etype}:{name}")
                if record:
                    scored[name] = record.best_effective
                elif initial_relevance is not None:
                    scored[name] = initial_relevance.get(f"{etype}:{name}", 0.0)
                else:
                    scored[name] = 0.0
            scoring[etype] = scored

        return scoring, path_records

    def get_schema_relationship_map(self) -> dict[str, dict[str, list[dict]]]:
        """Load relationship map from schema_classes.

        Returns:
            Dict of source_type -> {field_name: [{target_type, direction}, ...]}

        Each field's value is a list of (target_type, direction) entries. The
        natural outgoing edge is always present. When a relationship field is
        declared with ``traversal_direction: "both"`` in the schema, a reverse
        entry is added on the target type so the reverse edge can be walked
        (e.g. an element -> character relationship also lets a character reach
        the elements that reference it).
        """
        raw: dict[str, dict[str, list[dict]]] = {}

        def _add(source_type: str, field_name: str, target_type: str, direction: str):
            raw.setdefault(source_type, {}).setdefault(field_name, []).append(
                {"target_type": target_type, "direction": direction}
            )

        for schema_name, schema_class in self.schema_classes.items():
            source_type = self._singularize(schema_name)
            for field_name, config in schema_class.get_relationship_fields().items():
                raw_target = config.get("target_type", "unknown")
                if isinstance(raw_target, list):
                    target_types = [self._singularize(t) for t in raw_target]
                else:
                    target_types = [self._singularize(raw_target)]
                for target_type in target_types:
                    _add(source_type, field_name, target_type, "outgoing")
                    if config.get("traversal_direction") == "both":
                        # Reverse reachability: the target type can walk back to the
                        # source type along this field.
                        _add(target_type, field_name, source_type, "incoming")

        # Merge complementary outgoing+incoming entries that share a target into a
        # single "both" entry (e.g. a symmetric character <-> character tie).
        for fields in raw.values():
            for field_name, entries in fields.items():
                merged: dict[str, str] = {}
                for entry in entries:
                    prev = merged.get(entry["target_type"])
                    if prev is None:
                        merged[entry["target_type"]] = entry["direction"]
                    elif {prev, entry["direction"]} == {"outgoing", "incoming"}:
                        merged[entry["target_type"]] = "both"
                fields[field_name] = [
                    {"target_type": tt, "direction": d}
                    for tt, d in merged.items()
                ]

        return raw
