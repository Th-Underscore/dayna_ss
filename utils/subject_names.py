"""Schema-derived subject descriptors and registry.

The schema's `subjects` map (subject key -> descriptor) is the single source of
truth for subjects: struct/entry names, routing prose and the traits that
declare how a subject participates in the engine.

Shapes are derived from the declared structs rather than hardcoded:

- ``entries``    struct has an ``entries`` field (a ``dict[str, X]`` map), or is
                 itself an alias to a ``dict[str, X]`` map (bare entries map).
- ``archive``    struct has fields whose types are entry maps (archive buckets,
                 e.g. ``events.scenes``).
- ``singleton``  neither (e.g. the scene or world-info subject).

Scene-cast membership is derived from the scene struct's ``who`` fields: a
subject is in the cast when a ``who`` field name matches its subject key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def singularize(name: str) -> str:
    """Singular, lowercase entity type for a struct/entry name."""
    lower = name.lower()
    if lower.endswith("ies"):
        return lower[:-3] + "y"
    if lower.endswith("s"):
        return lower[:-1]
    return lower


@dataclass(frozen=True)
class SubjectDescriptor:
    key: str
    struct: str
    entry: str | None
    routing: str
    traits: Mapping[str, Any] = field(default_factory=dict)
    shape: str = "singleton"
    cast: bool = False
    archive_type: bool = False
    archive_buckets: tuple[str, ...] = ()
    relationship_fields: tuple[str, ...] = ()

    def trait(self, name: str, default: Any = None) -> Any:
        return self.traits.get(name, default)

    @property
    def retrieval(self) -> Mapping[str, Any]:
        block = self.traits.get("retrieval")
        return block if isinstance(block, Mapping) else {}

    @property
    def cap(self) -> int | None:
        cap = self.retrieval.get("cap")
        return cap if isinstance(cap, int) else None

    @property
    def importance_threshold(self) -> int:
        threshold = self.retrieval.get("importance_threshold")
        return threshold if isinstance(threshold, int) else 75

    @property
    def seed(self) -> bool:
        """Whether entries of this subject seed graph traversal (declared `retrieval.seed`)."""
        return bool(self.retrieval.get("seed", True))

    @property
    def scene_bucket(self) -> str | None:
        """Archive bucket holding scene records (declared `retrieval.scene_bucket`)."""
        bucket = self.retrieval.get("scene_bucket")
        return str(bucket) if isinstance(bucket, str) and bucket else None

    @property
    def enrich_fields(self) -> tuple[str, ...]:
        """Relationship fields to enrich from the graph: declared `enrich`, else
        every field the entry struct declares in its relationship_format."""
        declared = self.retrieval.get("enrich")
        if isinstance(declared, list):
            return tuple(str(f) for f in declared)
        return self.relationship_fields

    @property
    def entity_type(self) -> str:
        # The singular container struct is the entity type the schema's
        # relationship_format target_type values refer to (Characters ->
        # "character", Knowledge -> "knowledge", Events -> "event").
        return singularize(self.struct)

    @property
    def graph(self) -> bool:
        return bool(self.traits.get("graph", self.shape == "entries"))

    @property
    def decay(self) -> bool:
        return bool(self.traits.get("decay", False))

    @property
    def scene(self) -> bool:
        return bool(self.traits.get("scene", False))

    @property
    def world_info(self) -> bool:
        return bool(self.traits.get("world_info", False))

    @property
    def phase(self) -> dict | None:
        phase = self.traits.get("phase")
        return dict(phase) if isinstance(phase, dict) else None

    @property
    def order(self) -> int | None:
        order = self.traits.get("order")
        return order if isinstance(order, int) else None


class SubjectRegistry:
    """Process-wide registry of subject descriptors, bound from a schema."""

    def __init__(self) -> None:
        self._descriptors: dict[str, SubjectDescriptor] = {}

    # ── binding ────────────────────────────────────────────────────────────
    def configure(self, parser=None, subjects: Mapping[str, Any] | None = None) -> "SubjectRegistry":
        """Bind from a SchemaParser (derives shapes) or a raw subjects map."""
        self._descriptors = {}
        if parser is not None:
            self._bind_from_parser(parser)
        elif subjects:
            for key, entry in subjects.items():
                desc = dict(entry) if isinstance(entry, Mapping) else {"struct": entry}
                self._descriptors[key] = self._make_descriptor(key, desc, None)
        return self

    def _bind_from_parser(self, parser) -> None:
        schema_subjects = parser.schema.get("subjects", {}) or {}
        definitions = getattr(parser, "definitions", {}) or {}
        scene_desc = None
        for key, entry in schema_subjects.items():
            desc = dict(entry) if isinstance(entry, Mapping) else {"struct": entry}
            descriptor = self._make_descriptor(key, desc, definitions)
            self._descriptors[key] = descriptor
            if descriptor.scene:
                scene_desc = descriptor
        # Derive scene-cast membership from the scene struct's `who` fields.
        who_fields = self._who_fields(scene_desc, definitions) if scene_desc else set()
        if who_fields:
            for key, descriptor in list(self._descriptors.items()):
                if key in who_fields:
                    self._descriptors[key] = SubjectDescriptor(
                        key=descriptor.key, struct=descriptor.struct, entry=descriptor.entry,
                        routing=descriptor.routing, traits=descriptor.traits,
                        shape=descriptor.shape, cast=True,
                        archive_type=descriptor.archive_type,
                        archive_buckets=descriptor.archive_buckets,
                        relationship_fields=descriptor.relationship_fields,
                    )

    def _make_descriptor(self, key: str, desc: Mapping[str, Any], definitions) -> SubjectDescriptor:
        reserved = {"struct", "entry", "routing"}
        traits = {k: v for k, v in desc.items() if k not in reserved}
        struct = str(desc.get("struct", key))
        entry = desc.get("entry")
        shape, entry_name, buckets = self._derive_shape(struct, entry, definitions)
        container = (definitions or {}).get(struct)
        archive_type = bool(container is not None and self._is_archive_type(container))
        resolved_entry = str(entry) if entry else entry_name
        entry_class = (definitions or {}).get(resolved_entry or "")
        rel_fields: tuple[str, ...] = ()
        if entry_class is not None and hasattr(entry_class, "get_relationship_fields"):
            rel_fields = tuple((entry_class.get_relationship_fields() or {}).keys())
        return SubjectDescriptor(
            key=key,
            struct=struct,
            entry=resolved_entry,
            routing=str(desc.get("routing", "") or ""),
            traits=traits,
            shape=shape,
            cast=False,
            archive_type=archive_type,
            archive_buckets=tuple(buckets),
            relationship_fields=rel_fields,
        )

    @staticmethod
    def _resolve_alias(cls, depth: int = 0):
        while getattr(cls, "definition_type", None) == "alias" and depth < 8:
            try:
                cls = cls.get_field().type
            except Exception:
                break
            depth += 1
        return cls

    @classmethod
    def _dict_value_name(cls, type_hint) -> str | None:
        """Entry struct name if `type_hint` resolves to dict[str, X] (X a schema class)."""
        origin = getattr(type_hint, "__origin__", None)
        args = getattr(type_hint, "__args__", None)
        if origin is dict and args:
            value = cls._resolve_alias(args[1])
            name = getattr(value, "name", None)
            return name if isinstance(name, str) else None
        return None

    @classmethod
    def _derive_shape(cls, struct: str, entry: Any, definitions) -> tuple[str, str | None, tuple[str, ...]]:
        if not definitions:
            return "entries" if entry else "singleton", entry, ()
        container = definitions.get(struct)
        if container is None:
            return "entries" if entry else "singleton", entry, ()
        resolved = cls._resolve_alias(container)
        # Alias to dict[str, X] -> bare entries map.
        value_name = cls._dict_value_name(resolved)
        if value_name:
            return "entries", value_name, ()
        fields = resolved.get_fields() if hasattr(resolved, "get_fields") else []
        names = [f.name for f in fields]
        if "entries" in names:
            for f in fields:
                if f.name == "entries":
                    entry_name = cls._dict_value_name(cls._resolve_alias(f.type)) or entry
                    return "entries", entry_name, ()
        map_fields = [f for f in fields if cls._dict_value_name(cls._resolve_alias(f.type))]
        archive_fields = [
            f for f in map_fields
            if cls._is_archive_type(f.type) or cls._is_archive_type(cls._resolve_alias(f.type))
        ]
        if archive_fields:
            return "archive", entry, tuple(f.name for f in map_fields)
        return "singleton", entry, ()

    @staticmethod
    def _is_archive_type(cls) -> bool:
        """An archive type declares its own archive behaviour (template or trigger)."""
        defaults = getattr(cls, "defaults", None) or {}
        if "archive_template" in defaults:
            return True
        for actions in (getattr(cls, "trigger_map", None) or {}).values():
            for action in actions or ():
                act = action[0] if isinstance(action, tuple) else action
                if getattr(act, "name", "") == "CHECK_ARCHIVE" or act == "check_archive":
                    return True
        return False

    @staticmethod
    def _who_fields(scene_desc: SubjectDescriptor, definitions) -> set[str]:
        if not definitions:
            return set()
        container = definitions.get(scene_desc.struct)
        if container is None:
            return set()
        resolved = SubjectRegistry._resolve_alias(container)
        fields = resolved.get_fields() if hasattr(resolved, "get_fields") else []
        who = next((f for f in fields if f.name == "who"), None)
        if who is None:
            # who lives under the scene's state structs (start/now)
            for f in fields:
                inner = SubjectRegistry._resolve_alias(f.type)
                inner_fields = inner.get_fields() if hasattr(inner, "get_fields") else []
                who = next((g for g in inner_fields if g.name == "who"), None)
                if who is not None:
                    break
        if who is None:
            return set()
        who_struct = SubjectRegistry._resolve_alias(who.type)
        who_fields = who_struct.get_fields() if hasattr(who_struct, "get_fields") else []
        return {f.name for f in who_fields}

    # ── queries ────────────────────────────────────────────────────────────
    def all(self) -> list[SubjectDescriptor]:
        return list(self._descriptors.values())

    def keys(self) -> list[str]:
        return list(self._descriptors.keys())

    def get(self, key: str) -> SubjectDescriptor | None:
        return self._descriptors.get(key)

    def _first(self, predicate) -> SubjectDescriptor | None:
        for descriptor in self._descriptors.values():
            if predicate(descriptor):
                return descriptor
        return None

    def scene(self) -> SubjectDescriptor | None:
        return self._first(lambda d: d.scene)

    def world_info(self) -> SubjectDescriptor | None:
        return self._first(lambda d: d.world_info)

    def archive(self) -> SubjectDescriptor | None:
        return self._first(lambda d: d.shape == "archive")

    def scene_key(self) -> str:
        descriptor = self.scene()
        return descriptor.key if descriptor else "current_scene"

    def world_info_key(self) -> str:
        descriptor = self.world_info()
        return descriptor.key if descriptor else "general_info"

    def archive_key(self) -> str:
        descriptor = self.archive()
        return descriptor.key if descriptor else "events"

    def scene_bucket(self) -> str:
        descriptor = self.archive()
        bucket = descriptor.scene_bucket if descriptor else None
        return bucket or "scenes"

    def cast_subjects(self) -> list[SubjectDescriptor]:
        return [d for d in self._descriptors.values() if d.cast]

    def graph_subjects(self) -> list[SubjectDescriptor]:
        return [d for d in self._descriptors.values() if d.graph]

    def decay_subjects(self) -> list[SubjectDescriptor]:
        return [d for d in self._descriptors.values() if d.decay]

    def ordered(self) -> list[SubjectDescriptor]:
        return sorted(
            (d for d in self._descriptors.values() if d.order is not None),
            key=lambda d: d.order,
        )

    def struct_for(self, name: str) -> str:
        if name in self._descriptors:
            return self._descriptors[name].struct
        for descriptor in self._descriptors.values():
            if descriptor.entry and descriptor.entry.lower() == name.lower():
                return descriptor.entry
            if descriptor.struct.lower() == name.lower():
                return descriptor.struct
        return name.capitalize()

    def entry_struct_for(self, key: str) -> str:
        descriptor = self._descriptors.get(key)
        if descriptor and descriptor.entry:
            return descriptor.entry
        return self.struct_for(key)

    def key_for_struct(self, struct: str) -> str | None:
        for descriptor in self._descriptors.values():
            if descriptor.struct == struct or descriptor.entry == struct:
                return descriptor.key
        return None

    def key_for_entry(self, entry_struct: str) -> str | None:
        for descriptor in self._descriptors.values():
            if descriptor.entry == entry_struct:
                return descriptor.key
        return None

    def default_structs(self) -> dict[str, str]:
        return {d.key: d.struct for d in self._descriptors.values()}


SUBJECTS = SubjectRegistry()


def configure_subject_names(parser=None, subjects: Mapping[str, Any] | None = None) -> SubjectRegistry:
    """Bind the process-wide registry to a schema parser (or a raw subjects map)."""
    return SUBJECTS.configure(parser, subjects)


def struct_for(name: str) -> str:
    return SUBJECTS.struct_for(name)


def entry_struct_for(subject_key: str) -> str:
    return SUBJECTS.entry_struct_for(subject_key)
