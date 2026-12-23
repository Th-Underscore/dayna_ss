from __future__ import annotations
from typing import TYPE_CHECKING, Any

import re
from dataclasses import dataclass, field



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



from ...utils.background_importer import (
    start_background_import,
)


start_background_import("nltk")
start_background_import("spacy")
start_background_import("llama_index.core")
start_background_import("llama_index.core.node_parser", "SimpleNodeParser")
start_background_import("llama_index.core.indices.loading", "load_index_from_storage")
start_background_import("llama_index.core.settings", "Settings")
start_background_import("llama_index.core.schema", "TextNode")
start_background_import("llama_index.embeddings.huggingface", "HuggingFaceEmbedding")


from .decay_config import DecayConfig
from ...utils.subject_names import struct_for, entries_of
from ...utils.subject_names import SUBJECTS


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


class RetrieverRelevanceMixin:
    def _get_relevance_config(self, subject_type: str) -> list:
        """Read the relevance signal list from the schema for a subject type.

        Each entry is a bare string ("text", "topology", "relationship", "semantic")
        or a dict with a "signal" key plus params (e.g. {"signal": "structural", "field": "scenes"}).
        """
        if not self.schema_wrapper:
            return []
        fields = self.schema_wrapper.get_entity_fields(struct_for(subject_type))
        rel = fields.get("relevance", {}).get("default", [])
        return rel if isinstance(rel, list) else []

    def _signal_text(self, subject_type: str, context: str, entries: dict) -> set[str]:
        """Text co-occurrence: entry name/alias appears in the prose."""
        patterns, alias_map = self._create_entity_patterns(subject_type)
        found = self._extract_entity_names(patterns, alias_map, context)
        return set(n for n in found if n in entries)

    def _signal_relationship(self, subject_type: str, anchors: dict[str, set[str]], entries: dict) -> set[str]:
        """Relationship reference: an entry's own data references an already-relevant entity.

        Reads relationship_format from the schema to discover which fields
        hold references and what target type they point to.
        """
        if not self.schema_wrapper:
            return set()
        rel_fields = self.schema_wrapper.get_relationship_fields(struct_for(subject_type))
        matched: set[str] = set()
        for field_name, config in rel_fields.items():
            raw_target = config.get("target_type", "")
            if isinstance(raw_target, list):
                target_types = [struct_for(t) for t in raw_target]
            else:
                target_types = [struct_for(raw_target)]
            for target_type in target_types:
                anchor_names = anchors.get(target_type, set())
                if not anchor_names:
                    continue
                for entry_name, entry_data in entries.items():
                    if not isinstance(entry_data, dict):
                        continue
                    field_val = entry_data.get(field_name, {})
                    if isinstance(field_val, dict):
                        if any(a in field_val for a in anchor_names):
                            matched.add(entry_name)
        return matched

    def _signal_topology(self, subject_type: str, anchors: dict[str, set[str]], entries: dict) -> set[str]:
        """Topological proximity: the entity graph has a qualifying edge
        from an already-relevant entity to this subject's entry."""
        if not self.entity_graph:
            return set()
        matched: set[str] = set()
        desc = SUBJECTS.get(SUBJECTS.key_for_struct(subject_type) or "")
        target_lower = desc.entity_type if desc is not None else subject_type.lower()
        for anchor_type, anchor_names in anchors.items():
            if not anchor_names:
                continue
            for name in anchor_names:
                try:
                    neighbors = self.entity_graph.get_neighbors(
                        name, anchor_type.lower(), target_type=target_lower,
                    )
                    matched.update(n for n in neighbors if n in entries)
                except Exception:
                    pass
        return matched

    def _signal_structural(self, field: str, context: str, entries: dict) -> set[str]:
        """Structural membership: entry is a named child of a container field.

        Navigates into entries[field] to get the actual sub-entries, then
        checks if any sub-entry name appears in the context.
        """
        sub = entries.get(field, {})
        if not isinstance(sub, dict):
            return set()
        matched: set[str] = set()
        for name in sub:
            if re.search(r'\b' + re.escape(name) + r'\b', context, flags=re.IGNORECASE):
                matched.add(name)
        return matched

    def _signal_semantic(self, subject_type: str, context: str, entries: dict, already: set[str]) -> set[str]:
        """Semantic fallback: embedding similarity for names the other signals missed."""
        all_names = list(entries.keys())
        return set(self._semantic_entity_fallback(context, already, all_names))

    def _get_relevant_entries(
        self,
        subject_type: str,
        anchors: dict[str, set[str]],
        context: str,
    ) -> dict[str, dict]:
        """Schema-driven relevance dispatcher.

        Runs each signal from the subject's schema-declared relevance list,
        unioning the results. Returns {name: entry_data}.
        """
        desc = SUBJECTS.get(SUBJECTS.key_for_struct(subject_type) or "")
        entries = self._get_entries(
            self.subject(desc.key) if desc is not None else {},
            subject_type,
        )
        if not entries:
            return {}

        config = self._get_relevance_config(subject_type)
        if not config:
            return {}

        matched: set[str] = set()
        for signal in config:
            if isinstance(signal, str):
                sig = signal
                params = {}
            else:
                sig = signal.get("signal", "")
                params = signal

            if sig == "text":
                matched |= self._signal_text(subject_type, context, entries)
            elif sig == "relationship":
                matched |= self._signal_relationship(subject_type, anchors, entries)
            elif sig == "topology":
                matched |= self._signal_topology(subject_type, anchors, entries)
            elif sig == "structural":
                field = params.get("field", "")
                if field:
                    matched |= self._signal_structural(field, context, entries)
            elif sig == "semantic":
                matched |= self._signal_semantic(subject_type, context, entries, matched)

        return {n: entries[n] for n in matched if n in entries}

    def _select_relevant_events(
        self,
        context: str,
        current_scene: dict | None,
        max_events: int | None = None,
        extra_events: list[str] | None = None,
    ) -> dict[str, dict | list]:
        """Data-driven events selection for the retrieval context.

        This is the READ-side counterpart to the write-side events storage. The
        old path could only surface events that happened to exist as entity-graph
        milestone edges AND returned them in an ``{"entries": ...}`` shape the
        format template never reads — so the events block rendered ZERO sections
        every existing element — so the events block rendered ZERO sections
        even when events.json was full. Selection pools these channels, highest
        priority first: (1) the freshest declared number of records of each archive
        bucket (retrieval.recent), (2) events of the CURRENT scene (start at/after
        the scene's opening node), (3) name/alias match against the query context,
        (4) entity-graph picks, then fills remaining slots with the freshest
        leftovers. The pooled result is capped at max_events. Returns the FULL
        category shape the events format template renders
        (``{offscreen, scenes, events, chapters, beats, entries}``).
        """
        desc = SUBJECTS.get(SUBJECTS.archive_key())
        if max_events is None:
            max_events = desc.cap if desc is not None and desc.cap is not None else 8
        buckets = list(desc.archive_buckets) if desc is not None else []
        raw_buckets = self.archive_buckets()
        by_cat: dict[str, dict] = {}
        list_buckets: set[str] = set()
        for bucket in buckets:
            bd = raw_buckets.get(bucket)
            if isinstance(bd, list):
                list_buckets.add(bucket)
                by_cat[bucket] = {}
            elif isinstance(bd, dict):
                by_cat[bucket] = {k: v for k, v in bd.items() if isinstance(v, dict)}
            else:
                by_cat[bucket] = {}

        def _node_idx(data: dict) -> int:
            try:
                node = SUBJECTS.range_node(data, "start")
                return int(str(node).split("_")[0]) if node else -1
            except (AttributeError, TypeError, ValueError, IndexError):
                return -1

        # flattened name -> (category, data)
        flat: list[tuple[str, str, dict]] = []
        for cat, bucket in by_cat.items():
            flat.extend((n, cat, d) for n, d in bucket.items())

        ctx_n = context.casefold()
        order_index = {name: i for i, (name, _c, _d) in enumerate(flat)}
        by_name = {name: (cat, data) for name, cat, data in flat}

        def _channel_name_match() -> list[tuple[str, str, dict]]:
            matched: list[tuple[str, str, dict]] = []
            for name, cat, data in flat:
                aliases = data.get(SUBJECTS.archive_field("aliases", "aliases"))
                if not isinstance(aliases, (list, tuple)):
                    aliases = []
                hay = " ".join(
                    str(x).casefold()
                    for x in [name, data.get("formal_name"), *aliases]
                    if x
                )
                if hay and (hay in ctx_n or name.casefold() in ctx_n):
                    matched.append((name, cat, data))
            return matched

        def _channel_current_scene() -> list[tuple[str, str, dict]]:
            cs_start = -1
            if isinstance(current_scene, dict):
                node = SUBJECTS.scene_node(current_scene, "start")
                if node:
                    try:
                        cs_start = int(str(node).split("_")[0])
                    except (TypeError, ValueError, IndexError):
                        cs_start = -1
            if cs_start < 0:
                return []
            return [(n, c, d) for n, c, d in flat if _node_idx(d) >= cs_start]

        def _channel_recent() -> list[tuple[str, str, dict]]:
            if desc is None:
                return []
            recent: list[tuple[str, str, dict]] = []
            for bucket in buckets:
                count = desc.recent_for(bucket)
                bucket_map = by_cat.get(bucket) or {}
                if count <= 0 or not bucket_map:
                    continue
                entries = [(n, bucket, d) for n, d in bucket_map.items()]
                if any(_node_idx(d) >= 0 for _n, _c, d in entries):
                    entries.sort(key=lambda t: (_node_idx(t[2]), order_index.get(t[0], 0)), reverse=True)
                else:
                    entries.sort(key=lambda t: order_index.get(t[0], 0), reverse=True)
                recent.extend(entries[:count])
            return recent

        graph_picks = [(n, *by_name[n]) for n in (extra_events or ()) if n in by_name]

        picked: list[tuple[str, str, dict]] = []
        picked_keys: set[str] = set()
        for channel in (
            _channel_recent(),
            _channel_current_scene(),
            _channel_name_match(),
            graph_picks,
        ):
            for name, cat, data in channel:
                if len(picked) >= max_events:
                    break
                if name in picked_keys:
                    continue
                picked.append((name, cat, data))
                picked_keys.add(name)
        # Fill any remaining slots with the freshest leftovers.
        if len(picked) < max_events:
            rest = [(n, c, d) for n, c, d in flat if n not in picked_keys]
            rest.sort(key=lambda t: (_node_idx(t[2]), order_index.get(t[0], 0)), reverse=True)
            for name, cat, data in rest:
                if len(picked) >= max_events:
                    break
                picked.append((name, cat, data))
                picked_keys.add(name)
        picked.sort(key=lambda t: order_index.get(t[0], 0))

        result: dict[str, dict | list] = {}
        for bucket in by_cat:
            # List-shaped buckets keep their sequence shape (the template
            # iterates them as a sequence).
            if bucket in list_buckets:
                result[bucket] = [d for n, c, d in picked if c == bucket]
            else:
                result[bucket] = {n: d for n, c, d in picked if c == bucket}
        result["entries"] = {n: d for n, c, d in picked}
        return result

    def _recent_state_map(self, names: list[str]) -> dict[str, str]:
        """Freshest story fragment mentioning each name -> {name: text}.

        This is the per-entity 'latest state' surface: cards whose stored
        description went stale (the blade stayed 'oilcloth-wrapped' 10 turns
        after baring) still show what the STORY actually did with them most
        recently, from the message summaries (dense, recent) with a stored
        events fallback. Text is truncated to a compact line.
        """
        result: dict[str, str] = {}
        summaries = self._load_message_summaries()
        tokenized: list[tuple[int, set[str], str]] = []
        for idx, text in summaries:
            words = set(re.sub(r"[^a-z0-9 ]", " ", text.casefold()).split())
            tokenized.append((idx, words, text))
        for name in names:
            if not name:
                continue
            nf = name.casefold()
            hit = None
            for idx, words, text in reversed(tokenized):  # newest first
                if " " in name:
                    m = nf in text.casefold()
                else:
                    m = nf in words
                if m:
                    hit = (idx, text.strip())
                    break
            if hit:
                result[name] = "[msg %d] %s" % (hit[0], hit[1][:220])
                continue
            # events fallback: freshest event/scene whose text mentions the entity
            combined: dict[str, dict] = {}
            for bd in self.archive_buckets().values():
                if isinstance(bd, dict):
                    combined.update({k: v for k, v in bd.items() if isinstance(v, dict)})

            def _node(v: dict) -> int:
                try:
                    node = SUBJECTS.range_node(v, "start")
                    return int(str(node).split("_")[0]) if node else -1
                except (AttributeError, TypeError, ValueError, IndexError):
                    return -1

            best = None
            best_idx = -1
            for k, v in combined.items():
                blob = " ".join(str(x) for x in [k, *(v.get(f) for f in SUBJECTS.archive_field("text", []))] if x)
                if nf in blob.casefold():
                    idx = _node(v)
                    if idx > best_idx:
                        best_idx = idx
                        best = (k, v)
            if best:
                k, v = best
                _text = next((str(v.get(f)) for f in SUBJECTS.archive_field("text", []) if v.get(f)), "")
                result[name] = "[%s] %s" % (k, _text[:220])
        return result

    def _event_importance(self, data: dict) -> int:
        """importance.score of an event dict (0 when absent/non-int)."""
        imp = data.get(SUBJECTS.archive_field("importance", "importance"))
        if isinstance(imp, dict):
            s = imp.get("score")
            if isinstance(s, (int, float)):
                return int(s)
        return 0

    def _event_participants(self, data: dict) -> list[str]:
        """Event participant names, highest per-participant importance first."""
        parts = data.get(SUBJECTS.archive_field("participants", "participants"))
        if not isinstance(parts, dict):
            return []
        def _pimp(v: Any) -> int:
            if isinstance(v, dict):
                s = v.get("importance")
                if isinstance(s, dict):
                    sc = s.get("score")
                    if isinstance(sc, (int, float)):
                        return int(sc)
            return 0
        return sorted((n for n in parts if isinstance(n, str)), key=lambda n: _pimp(parts.get(n)), reverse=True)

    def _get_importance(self, item_data: dict, item_type: str, field_name: str) -> int:
        """Get importance score for an item using schema-driven path resolution.

        Args:
            item_data: The item's data dict (e.g., milestone, status)
            item_type: Parent entity type (e.g., "Character")
            field_name: Field name (e.g., "milestones", "group_status")

        Returns:
            Importance score (0-100) or 0 if not found
        """
        if not isinstance(item_data, dict):
            return 0
        if self.schema_wrapper:
            score = self._get_nested_field_value(item_data, item_type, "importance.score", None)
            if isinstance(score, int):
                return score
            if isinstance(score, dict):
                return score.get("score", 0)
            if score is None:
                path = f"{field_name}.importance.score"
                score = self._get_nested_field_value(item_data, item_type, path, None)
                if isinstance(score, int):
                    return score
                if isinstance(score, dict):
                    return score.get("score", 0)
        importance = item_data.get(SUBJECTS.field(SUBJECTS.key_for_entity_type(item_type) or "", "importance", "importance"), {})
        if isinstance(importance, dict):
            return importance.get("score", 0)
        return importance if isinstance(importance, int) else 0

    def _get_entries(self, data: dict, subject_type: str) -> dict:
        """Get entries from data dict using schema-driven key resolution.

        Args:
            data: The data dict (e.g., self.subject(SUBJECTS.key_for_struct('Character')))
            subject_type: Subject type (e.g., "Character", "Group")

        Returns:
            The entries dict or the data itself if no entries wrapper
        """
        return dict(entries_of(data))

    def _get_field_value(self, entity_data: dict, entity_type: str, field_name: str, default=None):
        """Get a field value from entity data using schema-driven resolution.

        Args:
            entity_data: The entity's data dict
            entity_type: Entity type (e.g., "Character", "Group")
            field_name: Field name
            default: Default value

        Returns:
            Field value or default
        """
        if self.schema_wrapper:
            return self.schema_wrapper.get_field_value(entity_data, entity_type, field_name, default)
        return entity_data.get(field_name, default)

    def _get_nested_field_value(self, entity_data: dict, entity_type: str, path: str, default=None):
        """Get a nested field value using schema-driven dot notation resolution.

        Args:
            entity_data: The entity's data dict
            entity_type: Entity type (e.g., "Character")
            path: Dot-separated path (e.g., "group_status.Rebel Force.importance.score")
            default: Default value

        Returns:
            Value at path or default
        """
        if self.schema_wrapper:
            return self.schema_wrapper.get_nested_field_value(entity_data, entity_type, path, default)
        from ...utils.helpers import split_keys_to_list
        parts = split_keys_to_list(path)
        current = entity_data
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return default
        return current if current is not None else default

    def _unified_entity_aggregation(
        self,
        initial_entities: dict[str, set[str]],
        importance_threshold: int = 75,
        max_depth: int = 10,
        decay_config: DecayConfig | None = None,
    ) -> dict[str, dict[str, float]]:
        if not getattr(self, 'entity_graph', None):
            fallback: dict[str, dict[str, float]] = {"character": {}, "group": {}, "event": {}}
            for etype, names in initial_entities.items():
                key = etype.lower()
                if key in fallback:
                    for name in names:
                        fallback[key][name] = float(importance_threshold)
            return fallback

        if decay_config is None:
            decay_config = DecayConfig()

        field_map = self.entity_graph.get_schema_relationship_map()

        seed_types = {desc.entity_type.lower() for desc in SUBJECTS.graph_subjects() if desc.seed}
        graph_initial: dict[str, set[str]] = {}
        for etype, names in initial_entities.items():
            if etype.lower() in seed_types:
                graph_initial[etype.lower()] = names

        initial_scene_entities: set[str] = set()
        for etype, names in graph_initial.items():
            for name in names:
                initial_scene_entities.add(f"{etype}:{name}")

        # ---- Pass 1: Broad Discovery ----
        init_rel: dict[str, float] = {}
        for etype, names in graph_initial.items():
            for name in names:
                init_rel[f"{etype}:{name}"] = float(decay_config.final_threshold)
        scoring, path_records = self.entity_graph.traverse_graph_detailed(
            graph_initial,
            initial_relevance=init_rel,
            field_map=field_map,
            decay_config=decay_config,
        )

        entity_relevance: dict[str, dict[str, float]] = {
            etype: {} for etype in scoring
        }

        def _apply_convergence(source_map: dict[str, dict[str, float]]):
            source_relevance: dict[str, float] = {}
            for etype, entities in source_map.items():
                for name, rel in entities.items():
                    # A seed's own relevance is its seed relevance, not its best
                    # inbound path (a group edge can cap it below the threshold).
                    source_relevance[f"{etype}:{name}"] = max(rel, init_rel.get(f"{etype}:{name}", 0.0))

            for etype, entities in source_map.items():
                for name, base_rel in entities.items():
                    record = path_records.get(f"{etype}:{name}")
                    if record is None:
                        entity_relevance[etype][name] = base_rel
                        continue

                    n_paths = len(record.source_ids)
                    if n_paths <= 1:
                        entity_relevance[etype][name] = base_rel
                        continue

                    total_vouch = 0.0
                    weighted_sum = 0.0
                    for source_id in record.source_ids:
                        src_rel = source_relevance.get(source_id, 50.0)
                        edge = self.entity_graph.get_edge(source_id, f"{etype}:{name}")
                        if edge is None:
                            continue
                        vouch = (src_rel / 100.0) * (edge.importance / 100.0)
                        total_vouch += vouch
                        weighted_sum += src_rel * vouch

                    if total_vouch == 0:
                        entity_relevance[etype][name] = base_rel
                        continue

                    pull_target = weighted_sum / total_vouch
                    pull_strength = min(1.0, total_vouch * decay_config.pull_rate)

                    # Convergence is a consensus boost; a weak co-vouch must not
                    # pull a node below its best single path.
                    relevance = max(base_rel, base_rel + (pull_target - base_rel) * pull_strength)
                    entity_relevance[etype][name] = relevance

        # ---- Pass 2: Convergence Scoring ----
        if decay_config.convergence_enabled:
            _apply_convergence(scoring)
        else:
            for etype, entities in scoring.items():
                for name, base_rel in entities.items():
                    entity_relevance[etype][name] = base_rel

        # ---- Pass 3: Re-traversal (optional) ----
        if decay_config.re_traverse_enabled:
            new_seeds: dict[str, float] = {}
            for etype, entities in entity_relevance.items():
                for name, rel in entities.items():
                    named_id = f"{etype}:{name}"
                    if rel >= decay_config.re_traverse_threshold and named_id not in initial_scene_entities:
                        new_seeds[named_id] = rel

            for seed_id, seed_rel in new_seeds.items():
                seed_type = seed_id.split(":")[0]
                seed_name = seed_id.split(":", 1)[1]
                for entries in field_map.get(seed_type, {}).values():
                    for entry in entries:
                        target_type = entry["target_type"]
                        nbrs = self.entity_graph.get_neighbors_decayed(
                            seed_name, seed_type,
                            source_relevance=seed_rel,
                            target_type=target_type,
                            decay_config=decay_config,
                            direction=entry["direction"],
                        )
                        for nbr in nbrs:
                            nbr_name = nbr["name"]
                            edge_imp = nbr["importance"]
                            if edge_imp < decay_config.re_traverse_min_importance:
                                continue
                            if nbr_name not in entity_relevance.get(target_type, {}):
                                if target_type not in entity_relevance:
                                    entity_relevance[target_type] = {}
                                path_min = min(seed_rel, float(edge_imp))
                                entity_relevance[target_type][nbr_name] = path_min

            # Note: _apply_convergence here uses the original path_records from Pass 1,
            # which don't include paths discovered during re-traversal. This means
            # convergence only reflects pre-re-traversal paths — intentional since
            # re-traversal is a secondary discovery pass using single-edge P4 decay.
            # If path_records were updated, re-run convergence would strengthen
            # entities with newly discovered paths.
            if decay_config.convergence_enabled:
                _apply_convergence(entity_relevance)

        # ---- Pass 4: Pruning ----
        final_threshold = decay_config.final_threshold
        pruned: dict[str, dict[str, float]] = {}
        for etype, entities in entity_relevance.items():
            scored = {
                name: rel
                for name, rel in entities.items()
                if rel >= final_threshold
            }
            if scored:
                pruned[etype] = scored

        return pruned

