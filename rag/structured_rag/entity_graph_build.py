"""
Entity Graph for structured relationship tracking.

Provides a graph-based representation of story entities (characters, groups, events, etc.)
and their relationships. Designed to be extensible for schema-driven configuration.
"""


from ...utils.helpers import load_json, _SUCCESS, _RESET, _BOLD
from ...utils.subject_names import SUBJECTS, entry_struct_for, singularize, entries_of
from .entity_graph_types import (
    EntityNode,
    Relationship,
)
from ...utils.log import log


class EntityGraphBuildMixin:
    @staticmethod
    def _resolve_definition(cls):
        """Unwrap a relationship_definition alias to the payload struct class."""
        for _ in range(4):
            if cls is None:
                return None
            if getattr(cls, "definition_type", None) == "alias":
                try:
                    cls = cls.get_field().type
                except Exception:
                    return None
                continue
            origin = getattr(cls, "__origin__", None)
            args = getattr(cls, "__args__", None)
            if origin in (list, dict) and args:
                cls = args[-1]
                continue
            return cls if hasattr(cls, "get_fields") else None
        return None

    def _payload_reader(self, relationship_def: str | None):
        """Reader for a relationship payload: a role (e.g. ``importance``) is read
        only when the schema's relationship_definition struct declares that field.
        An undeclared role yields the default; an unknown definition falls back to
        reading the role name directly."""
        cls = self._resolve_definition((self.schema_classes or {}).get(relationship_def or ""))
        if cls is None:
            return lambda payload, role, default=None: (
                payload.get(role, default) if isinstance(payload, dict) else default
            )
        declared = {f.name for f in cls.get_fields()}

        def read(payload, role, default=None):
            if not isinstance(payload, dict) or role not in declared:
                return default
            return payload.get(role, default)

        return read

    def _default_participant_type(self) -> str:
        """Entity type used for an untyped participant (the speakers subject)."""
        desc = SUBJECTS.get(SUBJECTS.speakers_key() or "")
        return desc.entity_type if desc is not None else "character"

    def _resolve_participant_id(self, participant: str) -> tuple[str, str]:
        """Resolve a participant name to (node_id, entity_type).

        Checks self.nodes for existing keys (including suffix matches for raw names),
        explicit prefixes, then defaults to character.
        """
        if participant in self.nodes:
            return participant, self.nodes[participant].type
        for node_id in self.nodes:
            if node_id.endswith(f":{participant}"):
                return node_id, self.nodes[node_id].type
        if ":" in participant:
            prefix = participant.split(":", 1)[0]
            return participant, prefix
        default_type = self._default_participant_type()
        return f"{default_type}:{participant}", default_type

    def _attach_participants_to_event(
        self, node_id: str, participants: list | dict, relationship_def: str | None = None, field_name: str = "participants"
    ) -> None:
        """Create participant nodes and relationship edges for an event/scene node.

        Handles both list and dict participant entries, extracting importance
        from dict shapes via the field's relationship_definition struct.
        """
        if not participants:
            return
        read = self._payload_reader(relationship_def)
        if isinstance(participants, dict):
            iterable = participants.items()
        else:
            iterable = enumerate(participants)

        for entry in iterable:
            if isinstance(entry, tuple) and len(entry) == 2:
                if isinstance(entry[0], str):
                    participant_name = entry[0]
                    participant_val = entry[1]
                else:
                    participant_name = None
                    participant_val = entry[1]
            else:
                participant_name = None
                participant_val = entry

            if isinstance(participant_val, str):
                participant_id, ptype = self._resolve_participant_id(participant_val)
                importance_val = 50
            elif isinstance(participant_val, dict):
                name = (
                    participant_name
                    or participant_val.get("name", "")
                    or participant_val.get("id", "")
                )
                if not name:
                    continue
                participant_id, ptype = self._resolve_participant_id(name)
                imp = read(participant_val, "importance", {})
                if isinstance(imp, dict):
                    importance_val = imp.get("score", 50)
                elif isinstance(imp, int):
                    importance_val = imp
                else:
                    importance_val = 50
            else:
                continue
            if participant_id not in self.nodes:
                pname = participant_id.split(":", 1)[1] if ":" in participant_id else participant_id
                self.nodes[participant_id] = EntityNode(
                    id=participant_id,
                    type=ptype,
                    name=pname,
                    data={}
                )
            self.relationships.append(Relationship(
                source_id=node_id,
                target_id=participant_id,
                relation="participant",
                status="event_participation",
                field_name=field_name,
                importance=importance_val
            ))

    def _build_from_source_files(self):
        """Build graph from source JSON files using schema-driven approach."""
        log.info(f"{_BOLD}Building entity graph from source files...{_RESET}")

        if self.schema_classes:
            self._build_from_schema()
        else:
            log.warning(f"No schema classes provided; entity graph stays empty")

        log.info(f"{_SUCCESS}Built entity graph with {len(self.nodes)} nodes and {len(self.relationships)} relationships{_RESET}")

        self.build_adjacency()

    def _build_from_schema(self):
        """Build graph using schema-defined relationship formats."""
        # Subject key -> struct name comes from the schema's subjects map; the
        # entity type is the struct name singularized.
        structs = self.subject_structs or SUBJECTS.default_structs()
        for subject_name, entry in structs.items():
            struct_name = entry.get("struct") if isinstance(entry, dict) else entry
            if not struct_name:
                continue
            filename = f"{subject_name}.json"
            schema_class = self.schema_classes.get(struct_name)
            if not schema_class:
                continue

            # relationship_format lives on the entry struct (e.g. Character,
            # which declares `knows`); the container alias only declares a subset.
            entry_class = self.schema_classes.get(entry_struct_for(subject_name))
            rel_fields = (entry_class or schema_class).get_relationship_fields()

            # Archive containers have nested buckets; archive types are their own bucket.
            desc = SUBJECTS.get(subject_name)
            if desc is not None and desc.shape == "archive":
                self._build_events(desc)
            elif desc is not None and desc.archive_type:
                self._build_arcs(desc, schema_rel_fields=rel_fields)
            else:
                path = self.history_path / filename
                if not path.exists() or "entries" not in (load_json(path) or {}):
                    continue
                self._build_entities_from_schema(self._singularize(struct_name), filename, rel_fields)

        # Apply bidirectional rules based on schema config
        self._apply_bidirectional_rules_from_schema()

    def _build_entities_from_schema(self, entity_type: str, filename: str, rel_fields: dict[str, dict]):
        """Build entities of a specific type using schema relationship config."""
        file_path = self.history_path / filename
        if not file_path.exists():
            return

        data = load_json(file_path)
        entries = entries_of(data)

        for entity_name, entity_data in entries.items():
            node_id = f"{entity_type}:{entity_name}"
            node = EntityNode(
                id=node_id,
                type=entity_type,
                name=entity_name,
                data=entity_data
            )

            if rel_fields:
                self._process_relationship_fields(node, entity_data, entity_type, entity_name, node_id, rel_fields)
            self.nodes[node_id] = node

    def _process_relationship_fields(
        self,
        node: EntityNode,
        entity_data: dict,
        entity_type: str,
        entity_name: str,
        node_id: str,
        rel_fields: dict[str, dict],
    ):
        """Process relationship fields defined in schema for a given entity node."""
        for field_name, rel_config in rel_fields.items():
            if field_name not in entity_data:
                continue

            field_data = entity_data[field_name]
            target_type = rel_config.get("target_type", "unknown")
            is_bidirectional = rel_config.get("bidirectional", False)
            relationship_def = rel_config.get("relationship_definition", "")
            default_importance = rel_config.get("default_importance")

            # Store original relationships in node
            node.relationships[field_name] = field_data

            # Build relationships based on field type
            if isinstance(field_data, dict) and rel_config.get("membership"):
                node.relationships["members"] = list(field_data.keys())
                self._process_group_membership(
                    node_id, field_data, target_type, field_name, default_importance, relationship_def
                )
            elif isinstance(field_data, dict):
                self._process_relationship_dict(
                    node_id, entity_name, target_type, field_data,
                    relationship_def, is_bidirectional, field_name, default_importance
                )
            elif isinstance(field_data, list):
                self._process_list_relationships(
                    node_id, entity_name, target_type, field_data, field_name, default_importance, relationship_def
                )

    def _resolve_target_id(self, target_type, target_name: str) -> str:
        """Resolve a target name to a node ID, trying each type in a polymorphic target_type list."""
        if isinstance(target_type, list):
            for t in target_type:
                candidate = f"{t}:{target_name}"
                if candidate in self.nodes:
                    return candidate
            # Fall back to first type in the list
            return f"{target_type[0]}:{target_name}" if target_type else f"unknown:{target_name}"
        return f"{target_type}:{target_name}"

    def _process_relationship_dict(
        self,
        source_id: str,
        source_name: str,
        target_type: str,
        rel_dict: dict,
        relationship_def: str,
        bidirectional: bool,
        field_name: str = "",
        default_importance: int | None = None,
    ):
        """Process a dictionary of relationships (target -> list of relationship objects).

        The value under each target may be a single relationship object (a dict with a
        ``relation`` key, per the ElementRelationships dataclass schema) or a list of them
        (per the CharacterRelationships alias schema). Normalize to a list so both shapes work.
        """
        read = self._payload_reader(relationship_def)
        for target_name, rel_list in rel_dict.items():
            if isinstance(rel_list, str):
                target_id = self._resolve_target_id(target_type, target_name)
                self.relationships.append(Relationship(
                    source_id=source_id,
                    target_id=target_id,
                    relation=rel_list,
                    status="",
                    field_name=field_name,
                    importance=default_importance or 0,
                ))
                continue
            if isinstance(rel_list, dict):
                rel_list = [rel_list]
            if not isinstance(rel_list, list):
                continue

            target_id = self._resolve_target_id(target_type, target_name)

            for rel in rel_list:
                if not isinstance(rel, dict):
                    continue

                # Extract importance data; a relationship with no importance of
                # its own falls back to the schema's default_importance.
                importance_data = read(rel, "importance", {})
                if isinstance(importance_data, dict):
                    importance = self._coerce_importance(importance_data.get("score", 0))
                    importance_reason = importance_data.get("reason", "")
                    faction = importance_data.get("faction", "neutral")
                else:
                    importance = self._coerce_importance(importance_data)
                    importance_reason = ""
                    faction = "neutral"
                if not importance and default_importance is not None:
                    importance = self._coerce_importance(default_importance)

                relationship = Relationship(
                    source_id=source_id,
                    target_id=target_id,
                    relation=read(rel, "relation", ""),
                    status=read(rel, "status", ""),
                    field_name=field_name,
                    importance=importance,
                    importance_reason=importance_reason,
                    faction=faction,
                    aliases=read(rel, "aliases", []),
                    events=read(rel, "events", []),
                    scenes=read(rel, "scenes", [])
                )
                self.relationships.append(relationship)

    def _process_group_membership(
        self, group_id: str, members: dict, target_type: str, field_name: str,
        default_importance: int | None = None, relationship_def: str | None = None
    ):
        """Process group membership (member -> group info entry)."""
        read = self._payload_reader(relationship_def)
        for char_name, char_info in members.items():
            if not isinstance(char_info, dict):
                continue

            relationship = Relationship(
                source_id=group_id,
                target_id=self._resolve_target_id(target_type, char_name),
                relation="member",
                status="group_membership",
                field_name=field_name,
                importance=default_importance if default_importance is not None else 50,
                events=read(char_info, "events", []),
                scenes=read(char_info, "scenes", [])
            )
            self.relationships.append(relationship)

    def _process_list_relationships(
        self,
        source_id: str,
        source_name: str,
        target_type: str,
        rel_list: list,
        field_name: str,
        default_importance: int | None = None,
        relationship_def: str | None = None,
    ):
        """Process a list of relationship targets (like milestones -> events, participants -> characters)."""
        read = self._payload_reader(relationship_def)
        for rel_item in rel_list:
            scenes = []
            if isinstance(rel_item, dict):
                target_name = read(rel_item, "title", "") or rel_item.get("name", "")
                importance_data = read(rel_item, "importance", {})
                if isinstance(importance_data, dict):
                    importance = self._coerce_importance(importance_data.get("score", 0))
                    importance_reason = importance_data.get("reason", "")
                    faction = importance_data.get("faction", "neutral")
                else:
                    importance = self._coerce_importance(importance_data)
                    importance_reason = ""
                    faction = "neutral"
                scenes = read(rel_item, "scenes", [])
                if not importance and default_importance is not None:
                    importance = self._coerce_importance(default_importance)
            elif isinstance(rel_item, str):
                target_name = rel_item
                importance = self._coerce_importance(default_importance) if default_importance is not None else 0
                importance_reason = ""
                faction = "neutral"
            else:
                continue

            if not target_name:
                continue

            target_id = self._resolve_target_id(target_type, target_name)
            relationship = Relationship(
                source_id=source_id,
                target_id=target_id,
                relation="participant",
                status=field_name,
                field_name=field_name,
                importance=importance,
                importance_reason=importance_reason,
                faction=faction,
                scenes=scenes
            )
            self.relationships.append(relationship)

    @staticmethod
    def _coerce_importance(value) -> int:
        """Coerce a raw importance score to int. The schema declares Importance.score
        as int, but LLMs occasionally emit a quoted numeric string; coerce at the
        parsing boundary so graph arithmetic (decay, averages) never meets a str."""
        # TODO: Aggregate errors and fix them via LLM
        if isinstance(value, bool):
            return 0
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            try:
                return int(float(value.strip()))
            except (ValueError, AttributeError):
                return 0
        return 0

    @staticmethod
    def _singularize(name: str) -> str:
        """Entity type for a subject key, struct name or entry struct name."""
        desc = SUBJECTS.get(name)
        if desc is None:
            key = SUBJECTS.key_for_struct(name)
            desc = SUBJECTS.get(key) if key else None
        if desc is not None:
            return desc.entity_type
        return singularize(name)

    def _apply_bidirectional_rules_from_schema(self):
        """Apply bidirectional relationship rules based on schema configuration."""
        # Get bidirectional rules from schema
        bidir_rules = []

        for schema_name, schema_class in self.schema_classes.items():
            rel_fields = schema_class.get_relationship_fields()
            for config in rel_fields.values():
                if config.get("bidirectional", False):
                    source_type = self._singularize(schema_name)
                    raw_target = config.get("target_type", "unknown")
                    if isinstance(raw_target, list):
                        for t in raw_target:
                            bidir_rules.append((source_type, self._singularize(t)))
                    else:
                        bidir_rules.append((source_type, self._singularize(raw_target)))

        # Mark relationships as bidirectional in metadata
        for rel in self.relationships:
            source_type = rel.source_id.split(":")[0]
            target_type = rel.target_id.split(":")[0]

            for src, tgt in bidir_rules:
                if source_type == src and target_type == tgt:
                    rel.bidirectional = True
                    break

    def _build_events(self, desc=None):
        """Build one node per entry of every archive bucket the schema declares."""
        desc = desc or SUBJECTS.get(SUBJECTS.archive_key())
        events_path = self.history_path / f"{SUBJECTS.archive_key()}.json"
        if not events_path.exists() or desc is None:
            return

        events_data = load_json(events_path)
        for bucket in desc.archive_buckets:
            bucket_data = events_data.get(bucket)
            if not bucket_data:
                continue
            node_type = self._bucket_entity_type(desc, bucket)
            participants_field = SUBJECTS.archive_field("participants", "participants")
            entry_class = self.schema_classes.get(desc.entry or "")
            rel_fields = (
                entry_class.get_relationship_fields()
                if entry_class is not None and hasattr(entry_class, "get_relationship_fields")
                else {}
            ) or {}
            participants_def = (rel_fields.get(participants_field) or {}).get("relationship_definition")
            for name, entry in self._iter_bucket_entries(bucket_data):
                node_id = f"{node_type}:{name}"
                node = EntityNode(id=node_id, type=node_type, name=name, data=entry)
                participants = entry.get(participants_field, []) if isinstance(entry, dict) else []
                if participants:
                    node.data["participants"] = participants
                    self._attach_participants_to_event(node_id, participants, participants_def, participants_field)
                self.nodes[node_id] = node

    @staticmethod
    def _iter_bucket_entries(bucket_data):
        """(name, entry) pairs for a bucket stored as a dict or as a list."""
        if isinstance(bucket_data, dict):
            for name, entry in bucket_data.items():
                if isinstance(entry, dict):
                    yield name, entry
            return
        if isinstance(bucket_data, list):
            for idx, entry in enumerate(bucket_data):
                if not isinstance(entry, dict):
                    continue
                name = entry.get("id") or entry.get("name") or entry.get("title") or f"entry_{idx}"
                yield name, entry

    def _bucket_entity_type(self, desc, bucket: str) -> str:
        """Node type for an archive bucket: its alias struct's `entity_type`, else singularized."""
        container = self.schema_classes.get(desc.struct)
        field = container.get_field(bucket) if hasattr(container, "get_field") else None
        type_name = getattr(field, "type", None) if field is not None else None
        if isinstance(type_name, str):
            bucket_class = self.schema_classes.get(type_name)
            declared = (getattr(bucket_class, "defaults", None) or {}).get("entity_type") if bucket_class else None
            if isinstance(declared, str) and declared:
                return declared
            return singularize(type_name)
        return singularize(bucket)

    def _build_arcs(self, desc=None, schema_rel_fields: dict[str, dict] | None = None):
        """Build arc nodes from the archive-type subject the schema declares."""
        desc = desc or self._first_archive_type_desc()
        if desc is None:
            return
        arcs_path = self.history_path / f"{desc.key}.json"
        if not arcs_path.exists():
            return

        arcs_data = load_json(arcs_path)
        if not isinstance(arcs_data, dict):
            return

        entries = entries_of(arcs_data)
        if not isinstance(entries, dict):
            return

        node_type = desc.entity_type
        for arc_title, arc_data in entries.items():
            if not isinstance(arc_data, dict):
                continue

            node_id = f"{node_type}:{arc_title}"
            node = EntityNode(
                id=node_id,
                type=node_type,
                name=arc_title,
                data=arc_data
            )
            self.nodes[node_id] = node

            if schema_rel_fields:
                self._process_relationship_fields(node, arc_data, node_type, arc_title, node_id, schema_rel_fields)

    @staticmethod
    def _first_archive_type_desc():
        for desc in SUBJECTS.all():
            if desc.archive_type:
                return desc
        return None

