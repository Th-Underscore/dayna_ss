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

