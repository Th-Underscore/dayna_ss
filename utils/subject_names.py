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

import re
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
    fields: Mapping[str, Any] = field(default_factory=dict)

    def trait(self, name: str, default: Any = None) -> Any:
        return self.traits.get(name, default)

    def field(self, role: str, default: Any = None) -> Any:
        """Nested field name for a structural role (declared `fields`, else derived)."""
        value = self.fields.get(role)
        return default if value is None else value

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
    def recent(self) -> int:
        """How many of the freshest entries are always retrieved (`retrieval.recent`, int form)."""
        value = self.retrieval.get("recent")
        return value if isinstance(value, int) and value > 0 else 0

    def recent_for(self, bucket: str) -> int:
        """How many of the freshest records of an archive bucket are always retrieved.

        `retrieval.recent` is either a bucket -> count mapping (an archive subject)
        or an int (an entries-shaped archive subject, or the scene bucket)."""
        value = self.retrieval.get("recent")
        if isinstance(value, Mapping):
            count = value.get(bucket)
            return count if isinstance(count, int) and count > 0 else 0
        if isinstance(value, int) and value > 0 and bucket == self.scene_bucket:
            return value
        return 0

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
    def props(self) -> bool:
        """Whether this subject is the prop/item vocabulary store."""
        return bool(self.traits.get("props", False))

    @property
    def speakers(self) -> bool:
        """Whether this subject's entries are the speaking roster (speaker attribution)."""
        return bool(self.traits.get("speakers", False))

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
        self._archive_bucket_types: dict[str, dict[str, str]] = {}

    # ── binding ────────────────────────────────────────────────────────────
    def configure(self, parser=None, subjects: Mapping[str, Any] | None = None) -> "SubjectRegistry":
        """Bind from a SchemaParser (derives shapes) or a raw subjects map."""
        self._descriptors = {}
        self._archive_bucket_types = {}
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
                        fields=descriptor.fields,
                    )
        self._archive_bucket_types = {
            key: types
            for key, descriptor in self._descriptors.items()
            if descriptor.shape == "archive"
            for types in (self._bucket_entity_types(descriptor, definitions),)
            if types
        }

    @classmethod
    def _bucket_entity_types(cls, descriptor: SubjectDescriptor, definitions) -> dict[str, str]:
        """Entity type each archive bucket declares (the bucket class's `defaults.entity_type`)."""
        container = (definitions or {}).get(descriptor.struct)
        if container is None or not hasattr(container, "get_fields"):
            return {}
        out: dict[str, str] = {}
        for f in container.get_fields():
            if f.name not in descriptor.archive_buckets:
                continue
            declared = (getattr(f.type, "defaults", None) or {}).get("entity_type")
            if isinstance(declared, str) and declared:
                out[f.name] = declared
        return out

    def _make_descriptor(self, key: str, desc: Mapping[str, Any], definitions) -> SubjectDescriptor:
        reserved = {"struct", "entry", "routing", "fields"}
        traits = {k: v for k, v in desc.items() if k not in reserved}
        declared_fields = desc.get("fields")
        fields = dict(declared_fields) if isinstance(declared_fields, Mapping) else {}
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
        derived_fields = self._derive_fields(struct, resolved_entry, entry_class, container, definitions)
        merged_fields = {**derived_fields, **fields}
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
            fields=merged_fields,
        )

    @classmethod
    def _derive_fields(cls, struct: str, entry: str | None, entry_class, container, definitions) -> dict[str, Any]:
        """Structural field roles derived from the struct shapes."""
        out: dict[str, Any] = {}
        if container is not None:
            key_field = (getattr(container, "defaults", None) or {}).get("key_field")
            if isinstance(key_field, str):
                out["key"] = key_field
        if entry_class is not None and hasattr(entry_class, "get_fields"):
            try:
                fields = entry_class.get_fields()
            except Exception:
                fields = []
            # message-range fields: entry fields whose type resolves to a struct holding `_message_node`
            range_fields = []
            for f in fields:
                inner = cls._resolve_alias(f.type)
                inner_fields = inner.get_fields() if hasattr(inner, "get_fields") else []
                if any(g.name == "_message_node" for g in inner_fields):
                    range_fields.append(f.name)
            if range_fields:
                out["start"] = range_fields[0]
                if len(range_fields) > 1:
                    out["end"] = range_fields[1]
            importance = next(
                (f.name for f in fields if getattr(cls._resolve_alias(f.type), "name", "") == "Importance"),
                None,
            )
            if importance:
                out["importance"] = importance
            if any(f.name == "aliases" for f in fields):
                out["aliases"] = "aliases"
        return out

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

    def speakers_key(self) -> str | None:
        descriptor = self._first(lambda d: d.speakers)
        return descriptor.key if descriptor else None

    def props_key(self) -> str | None:
        descriptor = self._first(lambda d: d.props)
        return descriptor.key if descriptor else None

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

    def key_for_entity_type(self, entity_type: str) -> str | None:
        """Subject key for a lowercase entity type (the relationship_format target_type vocabulary)."""
        resolved = self.target_for_entity_type(entity_type)
        return resolved[0] if resolved else None

    def bucket_entity_types(self, key: str) -> dict[str, str]:
        """Bucket -> entity type declared by an archive subject's buckets."""
        return dict(self._archive_bucket_types.get(key) or {})

    def target_for_entity_type(self, entity_type: str) -> tuple[str, str | None] | None:
        """(subject key, archive bucket) for a lowercase entity type.

        The bucket is None for an entries-shaped subject, and the bucket name for an
        archive bucket (`scene`, `chapter`, `beat`, `offscreen` on the Events subject).
        """
        wanted = str(entity_type or "").lower()
        for descriptor in self._descriptors.values():
            if descriptor.entity_type == wanted:
                return (descriptor.key, None)
        for key, types in (self._archive_bucket_types or {}).items():
            for bucket, declared in types.items():
                if declared == wanted:
                    return (key, bucket)
        return None

    def key_for_entry(self, entry_struct: str) -> str | None:
        for descriptor in self._descriptors.values():
            if descriptor.entry == entry_struct:
                return descriptor.key
        return None

    def default_structs(self) -> dict[str, str]:
        return {d.key: d.struct for d in self._descriptors.values()}

    # ── nested field roles ─────────────────────────────────────────────────
    def field(self, key: str, role: str, default: Any = None) -> Any:
        descriptor = self._descriptors.get(key)
        return descriptor.field(role, default) if descriptor is not None else default

    def scene_field(self, role: str, default: Any = None) -> Any:
        descriptor = self.scene()
        return descriptor.field(role, default) if descriptor is not None else default

    def archive_field(self, role: str, default: Any = None) -> Any:
        descriptor = self.archive()
        return descriptor.field(role, default) if descriptor is not None else default

    def scene_now(self, scene_data: Any) -> Mapping:
        """The scene's current-state block (`now` role on the scene struct)."""
        if not isinstance(scene_data, Mapping):
            return {}
        block = scene_data.get(self.scene_field("now", "now"))
        return block if isinstance(block, Mapping) else {}

    def scene_start(self, scene_data: Any) -> Mapping:
        if not isinstance(scene_data, Mapping):
            return {}
        block = scene_data.get(self.scene_field("start", "start"))
        return block if isinstance(block, Mapping) else {}

    def scene_who(self, scene_data: Any) -> Mapping:
        """The scene's present-cast buckets (`who` role inside `now`)."""
        block = self.scene_now(scene_data)
        who = block.get(self.scene_field("who", "who"))
        return who if isinstance(who, Mapping) else {}

    def scene_what(self, scene_data: Any) -> str:
        if not isinstance(scene_data, Mapping):
            return ""
        role = self.scene_field("what", "what")
        what = scene_data.get(role)
        if not isinstance(what, str):
            what = self.scene_now(scene_data).get(role)
        return what.strip() if isinstance(what, str) else ""

    def scene_when(self, scene_data: Any, part: str = "now") -> Mapping:
        """Timestamp block for the scene's `start` or `now` state."""
        block = self.scene_start(scene_data) if part == "start" else self.scene_now(scene_data)
        when = block.get(self.scene_field("when", "when"))
        return when if isinstance(when, Mapping) else {}

    def scene_node(self, scene_data: Any, part: str = "start") -> str:
        """Message node stamped on the scene's `start`/`now` timestamp."""
        when = self.scene_when(scene_data, part)
        node = when.get("_message_node")
        if isinstance(node, (str, int)) and node != "":
            return node
        block = self.scene_start(scene_data) if part == "start" else self.scene_now(scene_data)
        node = block.get("_message_node")
        return node if isinstance(node, (str, int)) else ""

    def cast_state(self, cast_entry: Any) -> Mapping:
        """Per-entity scene state block (`state` role on the scene cast entry)."""
        if not isinstance(cast_entry, Mapping):
            return {}
        state = cast_entry.get(self.scene_field("state", "state"))
        return state if isinstance(state, Mapping) else {}

    def entry_aliases(self, data: Any) -> list:
        """Alias list of an entry (the entry struct's declared `aliases` field)."""
        if not isinstance(data, Mapping):
            return []
        for descriptor in self._descriptors.values():
            role = descriptor.fields.get("aliases")
            if role and isinstance(data.get(role), (list, tuple)):
                return list(data[role])
        return []

    def range_node(self, entry: Any, which: str = "start") -> str:
        """Message node stamped on an archive entry's `start`/`end` timestamp."""
        if not isinstance(entry, Mapping):
            return ""
        block = entry.get(self.archive_field(which, which))
        if not isinstance(block, Mapping):
            return ""
        node = block.get("_message_node")
        return node if isinstance(node, (str, int)) else ""


SUBJECTS = SubjectRegistry()


def graph_schema_classes(parser) -> dict[str, Any]:
    """Structs the entity graph needs: the graph subjects' container and entry
    structs plus every relationship_definition struct their relationship_format
    fields declare (payload roles resolve against those definitions)."""
    definitions = getattr(parser, "definitions", {}) or {}
    names: list[str] = []
    for desc in SUBJECTS.graph_subjects():
        names.append(desc.struct)
        if desc.entry:
            names.append(desc.entry)
    rel_defs: set[str] = set()
    for name in names:
        cls = definitions.get(name)
        rel_fields = cls.get_relationship_fields() if cls is not None and hasattr(cls, "get_relationship_fields") else {}
        for cfg in (rel_fields or {}).values():
            definition = cfg.get("relationship_definition") if isinstance(cfg, Mapping) else None
            if definition:
                rel_defs.add(str(definition))
    classes = {n: definitions.get(n) for n in names + sorted(rel_defs)}
    return {k: v for k, v in classes.items() if v}


def entries_of(data: Any) -> Mapping:
    """The entry map of a container payload (the `entries` wrapper is the parser's map convention)."""
    if isinstance(data, Mapping):
        entries = data.get("entries")
        if isinstance(entries, Mapping):
            return entries
    return data if isinstance(data, Mapping) else {}


def configure_subject_names(parser=None, subjects: Mapping[str, Any] | None = None) -> SubjectRegistry:
    """Bind the process-wide registry to a schema parser (or a raw subjects map)."""
    return SUBJECTS.configure(parser, subjects)


def struct_for(name: str) -> str:
    return SUBJECTS.struct_for(name)


def entry_struct_for(subject_key: str) -> str:
    return SUBJECTS.entry_struct_for(subject_key)


# ── relationship referents (11.6.1 / 11.6.6 share this resolver) ─────────────


def dynamic_option_fields(schema_class) -> dict[str, Mapping]:
    """Relationship fields whose keys must name a live entry of the target subject.

    Declared per relationship spec (`relationship_format.<field>.dynamic_options: true`);
    the target subject comes from the same spec's `target_type`, so the policy is static
    and the values stay runtime state.
    """
    if schema_class is None:
        return {}
    try:
        declared = schema_class.get_relationship_fields() or {}
    except Exception:
        return {}
    return {
        name: spec
        for name, spec in declared.items()
        if isinstance(spec, Mapping) and spec.get("dynamic_options") and _is_map_field(schema_class, name)
    }


def _is_map_field(schema_class, name: str) -> bool:
    """True when the field is a mapping (its keys are referents, not list indices)."""
    fields = getattr(schema_class, "_fields", None)
    f = fields.get(name) if isinstance(fields, Mapping) else None
    if f is None:
        return True
    ftype = f.type
    for _ in range(8):
        if getattr(ftype, "definition_type", None) != "alias":
            break
        inner = getattr(ftype, "_field", None)
        if inner is None:
            break
        ftype = inner.type
    return getattr(ftype, "__origin__", None) is dict


def referent_targets(spec: Mapping) -> list[tuple[str, str | None]]:
    """(subject key, archive bucket) pairs a relationship spec's `target_type` resolves to."""
    target = spec.get("target_type")
    targets = target if isinstance(target, list) else [target]
    out: list[tuple[str, str | None]] = []
    for entity_type in targets:
        if not entity_type:
            continue
        resolved = SUBJECTS.target_for_entity_type(entity_type)
        if resolved and resolved not in out:
            out.append(resolved)
    return out


def referent_subject_keys(spec: Mapping) -> list[str]:
    """Subject keys a relationship spec's `target_type` resolves to (may be empty)."""
    keys: list[str] = []
    for key, _bucket in referent_targets(spec):
        if key not in keys:
            keys.append(key)
    return keys


def live_referent_keys(all_subjects_data, turn_new_entries, targets) -> set[str]:
    """Entry keys of the target subjects or archive buckets, plus anything minted earlier this turn."""
    live: set[str] = set()
    subjects = all_subjects_data or {}
    for target in targets:
        key, bucket = target if isinstance(target, tuple) else (target, None)
        data = subjects.get(key)
        if bucket:
            bucket_data = data.get(bucket) if isinstance(data, Mapping) else None
            live |= set(bucket_data.keys()) if isinstance(bucket_data, Mapping) else set()
        else:
            live |= set(entries_of(data).keys())
        live |= set((turn_new_entries or {}).get(key, set()) or ())
    return {k for k in live if isinstance(k, str) and not k.startswith("_")}


def nearest_referents(referent: str, live, limit: int = 3) -> list[str]:
    """Rank live keys by token overlap with a written referent (for retry feedback)."""
    want = {t for t in _referent_tokens(referent) if t}
    scored = []
    for key in live:
        have = {t for t in _referent_tokens(key) if t}
        shared = len(want & have)
        if not shared:
            continue
        scored.append((shared / max(1, len(want | have)), shared, key))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [key for _, _, key in scored[:limit]]


def _referent_tokens(value) -> list[str]:
    """Word tokens of a key: snake_case, spaced names and punctuation all split alike."""
    return [t for t in re.split(r"[^a-z0-9]+", str(value).lower()) if t]
