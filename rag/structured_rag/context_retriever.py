from __future__ import annotations
from typing import TYPE_CHECKING

import jsonc
import re
from dataclasses import dataclass, field
from pathlib import Path
import traceback
from os import PathLike

from ...utils.schema_parser import SchemaWrapper
from ...utils.subject_names import SUBJECTS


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
    from ...agents.summarizer import Summarizer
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
    _DEBUG,
    _WARNING,
)


from ...utils.background_importer import (
    start_background_import,
)

from .entity_graph import EntityGraph

start_background_import("nltk")
start_background_import("spacy")
start_background_import("llama_index.core")
start_background_import("llama_index.core.node_parser", "SimpleNodeParser")
start_background_import("llama_index.core.indices.loading", "load_index_from_storage")
start_background_import("llama_index.core.settings", "Settings")
start_background_import("llama_index.core.schema", "TextNode")
start_background_import("llama_index.embeddings.huggingface", "HuggingFaceEmbedding")


from .decay_config import DecayConfig
from .retriever_relevance import RetrieverRelevanceMixin
from .retriever_relationships import RetrieverRelationshipMixin
from .retriever_retrospective import RetrieverRetrospectiveMixin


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


class StoryContextRetriever(RetrieverRelevanceMixin, RetrieverRelationshipMixin, RetrieverRetrospectiveMixin):
    def __init__(self, history_path: PathLike, schema_classes: dict | None = None, summarizer: 'Summarizer' | None = None, rag_anchor_count: int | None = None, retrieval_order: list[str] | None = None, subject_structs: dict | None = None):
        """Initialize the context retriever with a history path.

        Args:
            history_path: Path to the history directory.
            schema_classes: Optional dict of ParsedSchemaClass objects for schema-driven entity graph.
            summarizer: Optional Summarizer instance for LLM-based speaker extraction.
        """
        history_path = Path(history_path)
        if not history_path.exists():
            raise ValueError(f"History path does not exist: {history_path}")
        self.history_path = history_path
        self.subject_structs = subject_structs or {}

        # Subject storage keyed by subject key, loaded from the schema's subjects map.
        self.subjects: dict[str, dict] = {}
        self.subject_paths: dict[str, Path] = {}
        for _desc in SUBJECTS.all():
            _path = history_path / f"{_desc.key}.json"
            self.subject_paths[_desc.key] = _path
            self.subjects[_desc.key] = self._load_json(_path)

        log.info(f"{_DEBUG}StoryContextRetriever loaded:")
        log.info(f"  history_path: {history_path}")
        for _desc in SUBJECTS.all():
            _data = self.subjects.get(_desc.key)
            _size = len(_data.get("entries", _data)) if isinstance(_data, dict) else 0
            log.info(f"  {_desc.key}: {_size} entries")
        log.info(f"{_RESET}")

        # Initialize entity graph for relationship tracking
        self.schema_classes = schema_classes or {}
        self.retrieval_order = retrieval_order or []
        self.schema_wrapper = SchemaWrapper(self.schema_classes) if self.schema_classes else None
        try:
            self.entity_graph = EntityGraph(history_path, persist=True, schema_classes=schema_classes, subject_structs=subject_structs)
            log.info(f"{_DEBUG}EntityGraph initialized with {len(self.entity_graph.nodes)} nodes{_RESET}")
        except Exception as e:
            log.error(f"{_ERROR}Failed to initialize EntityGraph: {e}{_RESET}")
            self.entity_graph = None

        # Store summarizer and pass to chunker for LLM-based speaker extraction
        self.summarizer = summarizer
        # TODO: Make this configurable via UI toggle
        self.use_llm_for_speakers = True  # Toggle: True to always use LLM, False to use regex/spaCy
        characters_map = self.subject(SUBJECTS.key_for_struct('Character')).get("entries", self.subject(SUBJECTS.key_for_struct('Character')))
        groups_map = self.subject(SUBJECTS.key_for_struct('Group')).get("entries", self.subject(SUBJECTS.key_for_struct('Group')))
        persist_mi_copies = True
        if summarizer is not None:
            persist_mi_copies = bool(summarizer.config.get("persist_message_index_copies", True))
        try:
            self.chunker = MessageChunker(history_path, characters_map, groups_map, self.subject(SUBJECTS.key_for_struct('Element')), self.subject(SUBJECTS.archive_key()), self.subject(SUBJECTS.scene_key()), summarizer=summarizer, use_llm_for_speakers=self.use_llm_for_speakers, persist_message_index_copies=persist_mi_copies)
        except Exception as e:
            log.info(f"[RAG] MessageChunker unavailable ({e.__class__.__name__}): {e}")
            log.info("[RAG] RAG similarity search disabled; entity graph traversal still active.")
            self.chunker = self._build_docstore_shim(history_path, persist_mi_copies)

        # Create entity name patterns for recognition (from both JSON and graph)
        self._entity_patterns: dict[str, dict[str, re.Pattern]] = {}
        self._entity_alias_maps: dict[str, dict[str, str]] = {}
        for _st in self.retrieval_order:
            _st_cap = struct_for(_st)
            self._entity_patterns[_st_cap], self._entity_alias_maps[_st_cap] = self._create_entity_patterns(_st_cap)

        self.rag_anchor_count = int(rag_anchor_count) if rag_anchor_count else _RAG_ANCHOR_COUNT_DEFAULT

    def subject(self, key: str | None) -> dict:
        if not key:
            return {}
        subjects = getattr(self, "subjects", None) or {}
        data = subjects.get(key) if key in subjects else getattr(self, key, None)
        return data if isinstance(data, dict) else {}

    def subject_path(self, key: str | None) -> Path:
        key = key or ""
        paths = getattr(self, "subject_paths", None) or {}
        if key in paths:
            return paths[key]
        return Path(getattr(self, "history_path", ".")) / f"{key}.json"

    def subject_entries(self, key: str | None) -> dict:
        data = self.subject(key)
        entries = data.get("entries", data)
        return entries if isinstance(entries, dict) else {}

    @staticmethod
    def _build_docstore_shim(history_path: PathLike, persist_copies: bool = True):
        """Build a minimal chunker shim that exposes index.docstore.docs.

        When MessageChunker cannot be constructed (e.g. llama_index import
        deadlock on WSL), DSS rolling summaries are still available from the
        persisted docstore.json. This shim provides just enough interface for
        ``_load_summary_nodes`` to read them.
        """
        from .message_chunker import message_index_dir

        docstore_path = message_index_dir(history_path, persist_copies) / "docstore.json"
        if not docstore_path.exists():
            return None

        class _ShimNode:
            def __init__(self, data: dict):
                self.metadata = data.get("metadata", {})
                self.text = data.get("text", "")

        class _ShimDocstore:
            def __init__(self, docs: dict):
                self.docs = docs

        class _ShimIndex:
            def __init__(self, docstore):
                self.docstore = docstore

        class _ShimChunker:
            def __init__(self, index):
                self.index = index

        try:
            with open(docstore_path) as f:
                raw = jsonc.load(f)
            data_map = raw.get("docstore/data", {})
            docs = {}
            for node_id, entry in data_map.items():
                # Each entry is {"__data__": {text, metadata, ...}, "__type__": "1"}
                node_data = entry.get("__data__", {}) if isinstance(entry, dict) else {}
                text = node_data.get("text", "")
                meta = dict(node_data.get("metadata", {}))
                docs[node_id] = _ShimNode({"metadata": meta, "text": text})
            if not docs:
                return None
            return _ShimChunker(_ShimIndex(_ShimDocstore(docs)))
        except Exception as e:
            log.info(f"[RAG] docstore shim failed: {e}")
            return None

    # Subjects whose entries are referenced by name in prose and therefore
    # need compiled name patterns for text extraction. Adding a new subject


    # Cosine threshold for semantic entity matching. High on purpose:
    # this is a fallback for names the regex stage missed, so precision
    # matters more than recall. 0.85 ≈ same entity referred to
    # descriptively; near-names ("Kael" vs "Kaelan") typically score
    # 0.75-0.82 and are correctly rejected.
    _SEMANTIC_ENTITY_THRESHOLD = 0.85

    _R10_STOP = {"the", "a", "an", "of", "and", "at", "in", "to", "for", "on", "with", "during", "after", "before"}
    _R10_WORD = re.compile(r"[a-z0-9']+")


    # ── Schema-driven relevance dispatcher ──────────────────────────────────


    def _load_message_summaries(self) -> list[tuple[int, str]]:
        """[(message_idx, text)] from the chunker's summary nodes, ascending,
        deduped by message_idx (newest write wins). None-safe.
        """
        try:
            chunker = getattr(self, "chunker", None)
            index = getattr(chunker, "index", None)
            docs = getattr(index, "docstore", None)
            if docs is None:
                return []
            by_idx: dict[int, str] = {}
            for node in getattr(docs, "docs", {}).values():
                meta = getattr(node, "metadata", None) or {}
                if not meta.get("is_summary"):
                    continue
                idx = meta.get("message_idx")
                if not isinstance(idx, int) or idx < 0:
                    continue
                text = getattr(node, "text", None) or ""
                if isinstance(text, str) and text.strip():
                    by_idx[idx] = text.strip()
            return sorted(by_idx.items())
        except Exception:
            return []


    def _get_message_chunks(self, scene_name: str = None) -> list[str]:
        """Retrieve relevant message chunks based on scene or context."""
        messages = []

        if self.chunker is None:
            return messages

        # Get message indices from current scene
        current_scene = self.get_current_scene()
        if current_scene and "messages" in current_scene:
            for msg_range in current_scene["messages"]:
                start, end = msg_range
                # Adjust indices for 1-based indexing in query
                query = f"message_idx:[{start + 1} TO {end + 1}]"
                results = self.chunker.query_similar(query)
                if results and results["documents"]:
                    messages.extend(results["documents"])

        return messages

    # ------------------------------------------------------------------ #
    # RAG fan-out (rag_redesign_p1.md, Decisions 1 + 2)
    # ------------------------------------------------------------------ #
    # The old path fed the ENTIRE rendered context (~14.7k tokens) as ONE embedding
    # query. The 384-token-cap embedder kept only the first 384 tokens = 100% static
    # system-prompt boilerplate; every story marker sat past the cut, so per-turn query
    # vectors were ~identical (measured cosine 1.00000) and the ranking was noise.
    # The fix is query CONSTRUCTION, not the model: fan out over N short POINTED anchor
    # queries, each built deterministically from already-computed signals (cast,
    # mentioned entities, event anchors, stale roster) and each inside the 384-token
    # window, so each is a genuinely discriminative vector. No new model, ~0.3s, 0 VRAM.
    _ANCHOR_CHAR_BUDGET = 240  # chars per anchor (well inside the 384-token window)


    def _build_retrieval_anchors(
        self,
        context: str,
        last_x_messages: list[str],
        current_scene: dict | None,
        n: int,
    ) -> list[str]:
        """Build up to ``n`` short, POINTED, delta-framed retrieval anchor strings.

        Every input is already computed deterministically each turn, so this needs no
        model. Each anchor is a high-relevance subset (an event + its scoped cast, a
        mentioned entity + its recent state, the current-scene cast, or the stale
        roster) framed as "what is new/changing within <scope>" — the DELTA, never a
        re-surfacing of state already carried by general_info, the chapter/arc digests,
        and the entity graph. A bare entity name is too broad; an entity plus its event
        bounds is the narrowest honest unit. Each string is capped at
        _ANCHOR_CHAR_BUDGET so it stays inside the embedder's 384-token window.
        """
        anchors: list[str] = []
        seen: set[str] = set()

        def _push(text: str) -> None:
            t = " ".join(str(text).split())
            if not t:
                return
            key = t.casefold()
            if key in seen:
                return
            seen.add(key)
            anchors.append(t[: self._ANCHOR_CHAR_BUDGET])

        # 1) Event anchors: high-importance events first (the user's event-bounded
        #    instinct, in embedding form). Each = event title + its scoped cast +
        #    "what is new/developing within it".
        ev_flat: list[tuple[str, dict]] = []
        for bucket in ("offscreen", "scenes", "events", "chapters"):
            bd = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", bucket, {}) or {}
            if isinstance(bd, dict):
                ev_flat.extend((nm, d) for nm, d in bd.items() if isinstance(d, dict))
        ev_flat.sort(key=lambda t: self._event_importance(t[1]), reverse=True)
        for _nm, data in ev_flat:
            if len(anchors) >= n:
                break
            title = data.get("name") or _nm
            cast = self._event_participants(data)[:5]
            if cast:
                _push(f"{title} — {', '.join(cast)}: what is new or developing within this event")
            else:
                _push(f"{title}: what is new or developing within this event")

        # 2) Mentioned-entity anchors: entities actually mentioned in the recent
        #    dialogue, each paired with its freshest recent state (the delta).
        recent_text = "\n".join(last_x_messages or [])
        mentioned = self._extract_entity_names(self._entity_patterns.get("Character", {}), self._entity_alias_maps.get("Character", {}), recent_text)
        if not mentioned:
            mentioned = self._extract_entity_names(self._entity_patterns.get("Character", {}), self._entity_alias_maps.get("Character", {}), context)
        recent_state = self._recent_state_map(mentioned)
        for name in mentioned:
            if len(anchors) >= n:
                break
            rs = recent_state.get(name)
            if rs:
                _push(f"{name}: what has changed or is developing relative to — {rs}")
            else:
                _push(f"{name}: what is new or changing")

        # 3) Current-scene cast anchor: who is present now + what is shifting between
        #    them (the live scene, the highest-salience delta).
        if isinstance(current_scene, dict):
            who = (current_scene.get("now") or {}).get("who") or {}
            _raw_names: list[str] = []
            chars = who.get("characters")
            if isinstance(chars, dict):
                _raw_names = [c.get("name") for c in chars.values() if isinstance(c, dict) and c.get("name")]
            elif isinstance(chars, list):
                _raw_names = [c.get("name") for c in chars if isinstance(c, dict) and c.get("name")]
            # Collapse alias-duplicate display names (multiple distinct graph nodes can
            # share a display name) so the anchor isn't padded with repeats. Order is
            # preserved and nothing in the store is mutated — only the anchor string.
            cast_names: list[str] = []
            _seen_names: set[str] = set()
            for c in _raw_names:
                if c and c not in _seen_names:
                    _seen_names.add(c)
                    cast_names.append(c)
            if cast_names:
                _push(f"current scene: {', '.join(cast_names[:6])} — what is shifting or developing among them")

        # 4) Stale-roster anchor: entities that have gone quiet — what has changed for
        #    them since they left the active cast (catches off-screen developments).
        stale = (getattr(self, "_last_stale_entities", None) or set())
        for name in sorted(stale):
            if len(anchors) >= n:
                break
            _push(f"{name}: what has changed since they were last active")

        # 5) Recency fallback: if we still have room, the freshest real exchange
        #    verbatim (never boilerplate) — a guaranteed non-collapsed anchor.
        if len(anchors) < n:
            for msg in reversed(last_x_messages or []):
                if len(anchors) >= n:
                    break
                _push(str(msg))

        return anchors

    def _fanout_query_messages(
        self,
        anchors: list[str],
        n_results: int = 5,
        current_context: str = "",
        last_x_messages: list[str] | None = None,
    ) -> tuple[list[str], list[dict]]:
        """Fan out over N short anchor queries, pool, dedup, and recency re-rank.

        Replaces the single collapsed-blob embed. Each anchor is queried independently
        (each a discriminative vector within the 384-token window); the pooled
        candidates are deduped by message_idx (summary node preferred) and re-ranked
        by the SAME recency banding as ``query_messages`` (recent band first, summary
        preferred, similarity as tiebreak). If no anchors are available, falls back to
        the legacy single-blob path so we never do worse than before.
        """
        anchors = [a for a in (anchors or []) if a and a.strip()]
        if not anchors:
            # No deterministic anchors available — legacy single-blob fallback.
            if current_context is not None:
                return self.query_messages(current_context, n_results=n_results)
            return [], []

        # Pool candidates across all anchors (per-anchor recency re-rank, then pool).
        per_anchor: list[tuple[str, dict]] = []
        for anchor in anchors:
            try:
                docs, metas = self.query_messages(anchor, n_results=n_results)
            except Exception:
                continue
            per_anchor.extend(zip(docs, metas))

        if not per_anchor:
            return [], []

        # Global dedup by message_idx (summary node preferred) + recency re-rank.
        def _idx(meta: dict) -> int:
            v = (meta or {}).get("message_idx")
            return v if isinstance(v, int) and v >= 0 else -1

        max_idx = max((_idx(m) for _d, m in per_anchor), default=-1)
        # Preserve first-seen (similarity) order as the final tiebreak.
        final: list[tuple[int, int, int, int, str, dict]] = []
        for pos, (doc, meta) in enumerate(per_anchor):
            idx = _idx(meta)
            if idx < 0:
                final.append((2, 0, 0, pos, str(doc), meta or {}))
            elif max_idx - idx <= _RAG_RECENCY_MESSAGES:
                final.append((0, -idx, -1 if (meta or {}).get("is_summary") else 0, pos, str(doc), meta or {}))
            else:
                final.append((1, -idx, -1 if (meta or {}).get("is_summary") else 0, pos, str(doc), meta or {}))
        final.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

        chosen_messages: list[str] = []
        chosen_metadata: list[dict] = []
        seen_idx: set[int] = set()
        for _b, _neg, _sp, _p, doc, meta in final:
            idx = _idx(meta)
            if idx >= 0 and idx in seen_idx:
                continue
            if idx >= 0:
                seen_idx.add(idx)
            chosen_messages.append(doc)
            chosen_metadata.append(meta)
            if len(chosen_messages) >= n_results:
                break
        return chosen_messages, chosen_metadata

    def query_messages(self, query: str, n_results: int = 5) -> tuple[list[str], list[dict]]:
        """Query message chunks with semantic search, re-ranked for RECENCY.

        Raw similarity over a long history re-serves STALE beats (measured: the
        pact-hall beat stayed a top hit at consecutive checkpoints because the
        query re-describes the same subject matter). This fetches more candidates
        and re-ranks by how fresh each message is: messages within
        _RAG_RECENCY_MESSAGES of the newest outrank anything older; within a
        recency band, the raw similarity order is kept; summary nodes are
        preferred per message (they carry the compressed 'what happened').

        Returns:
            tuple of (messages, metadata)
        """
        if self.chunker is None:
            return [], []
        try:
            candidate_n = max(n_results * 6, 30)
            results = self.chunker.query_similar(query, n_results=candidate_n)
            docs = results.get("documents", []) or []
            metas = results.get("metadatas", []) or []
            if not docs:
                return [], []

            def _idx(meta: dict) -> int:
                v = meta.get("message_idx")
                return v if isinstance(v, int) and v >= 0 else -1

            max_idx = max((_idx(m) for m in metas), default=-1)
            # Similarity order preserved as a tiebreak (position-based, so no
            # score-polarity assumption across retriever backends).
            # Sort key: band (0 recent / 1 older / 2 unknown) -> newest idx
            # first -> summary-node preference -> original similarity position.
            final: list[tuple[int, int, int, int, str, dict]] = []
            for pos, (doc, meta) in enumerate(zip(docs, metas)):
                idx = _idx(meta)
                if idx < 0:
                    final.append((2, 0, 0, pos, str(doc), meta or {}))
                elif max_idx - idx <= _RAG_RECENCY_MESSAGES:
                    final.append((0, -idx, -1 if meta.get("is_summary") else 0, pos, str(doc), meta or {}))
                else:
                    final.append((1, -idx, -1 if meta.get("is_summary") else 0, pos, str(doc), meta or {}))
            final.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
            # Dedupe by message_idx, preferring the summary node for each index.
            chosen_messages: list[str] = []
            chosen_metadata: list[dict] = []
            seen_idx: set[int] = set()
            for _b, _neg, _sp, _p, doc, meta in final:
                idx = _idx(meta)
                if idx >= 0 and idx in seen_idx:
                    continue
                if idx >= 0:
                    seen_idx.add(idx)
                chosen_messages.append(doc)
                chosen_metadata.append(meta)
                if len(chosen_messages) >= n_results:
                    break
            return chosen_messages, chosen_metadata
        except Exception as e:
            log.warning(f"{_WARNING}query_messages re-rank failed ({e}); falling back to raw similarity{_RESET}")
            try:
                results = self.chunker.query_similar(query, n_results=n_results)
                return (results.get("documents", []) or []), (results.get("metadatas", []) or [])
            except Exception:
                return [], []


    def _collect_scene_entities(self, result, current_scene: dict, context_to_search: str) -> tuple[list, list, list]:
        """Scene cast plus mentions, semantic fallback and the relevance dispatcher.
        Populates result.scene_entities and returns the three anchor name lists."""
        # Get characters from current scene and context
        scene_characters = []
        if current_scene and "who" in current_scene.get("now", {}):
            for char in current_scene["now"]["who"].get("characters", []):
                if not isinstance(char, dict) or not char.get("name"):
                    continue
                log.info(f'{char["name"]} - {scene_characters}')
                if char["name"] not in scene_characters:
                    scene_characters.append(char["name"])
        result.scene_entities["characters"] = set(scene_characters)

        # Add characters mentioned in context and last messages
        mentioned_characters = self._extract_entity_names(self._entity_patterns.get("Character", {}), self._entity_alias_maps.get("Character", {}), context_to_search)
        for char in mentioned_characters:
            if char not in scene_characters:
                scene_characters.append(char)

        # Semantic fallback: catch characters referred to descriptively
        # that the regex stage missed (e.g. "the security captain" → "Captain Kael")
        _all_char_names = list(self._get_entries(self.subject(SUBJECTS.key_for_struct('Character')), "Character").keys())
        _semantic_chars = self._semantic_entity_fallback(
            context_to_search, set(scene_characters), _all_char_names
        )
        for char in _semantic_chars:
            if char not in scene_characters:
                scene_characters.append(char)
        if _semantic_chars:
            log.info(f"{_DEBUG}semantic entity fallback: +{len(_semantic_chars)} characters {_semantic_chars}{_RESET}")

        # Get elements from current scene
        scene_elements = []
        if current_scene and "who" in current_scene.get("now", {}):
            for element in current_scene["now"]["who"].get("elements", []):
                if isinstance(element, dict) and element.get("name") and element["name"] not in scene_elements:
                    scene_elements.append(element["name"])
        result.scene_entities["elements"] = set(scene_elements)

        # Add elements mentioned in context and last messages
        mentioned_elements = self._extract_entity_names(self._entity_patterns.get("Element", {}), self._entity_alias_maps.get("Element", {}), context_to_search)
        for element in mentioned_elements:
            if element not in scene_elements:
                scene_elements.append(element)

        # Semantic fallback for elements (same rationale as characters)
        _all_elem_names = list(self.subject(SUBJECTS.key_for_struct('Element')).get("entries", self.subject(SUBJECTS.key_for_struct('Element'))).keys())
        _semantic_elems = self._semantic_entity_fallback(
            context_to_search, set(scene_elements), _all_elem_names
        )
        for element in _semantic_elems:
            if element not in scene_elements:
                scene_elements.append(element)
        if _semantic_elems:
            log.info(f"{_DEBUG}semantic entity fallback: +{len(_semantic_elems)} elements {_semantic_elems}{_RESET}")

        # Get groups from current scene
        scene_groups = []
        if current_scene and "who" in current_scene.get("now", {}):
            for grp in current_scene["now"]["who"].get("groups", []):
                if isinstance(grp, dict) and grp.get("name") and grp["name"] not in scene_groups:
                    scene_groups.append(grp["name"])
                elif isinstance(grp, str) and grp and grp not in scene_groups:
                    scene_groups.append(grp)
        result.scene_entities["groups"] = set(scene_groups)

        # Dedup guards make this a no-op for subjects already fully covered
        # (Character: text+semantic); it adds new signals for the rest.
        if self.retrieval_order:
            _anchor_map: dict[str, set[str]] = {
                "Character": set(scene_characters),
                "Element": set(scene_elements),
                "Group": set(scene_groups),
            }
            for _st in self.retrieval_order:
                _st_cap = struct_for(_st)
                _rel = self._get_relevant_entries(_st_cap, _anchor_map, context_to_search)
                if not _rel:
                    continue
                _names = set(_rel.keys())
                if _st_cap == "Character":
                    for n in _names:
                        if n not in scene_characters:
                            scene_characters.append(n)
                    _anchor_map["Character"] = set(scene_characters)
                elif _st_cap == "Element":
                    for n in _names:
                        if n not in scene_elements:
                            scene_elements.append(n)
                    _anchor_map["Element"] = set(scene_elements)
                elif _st_cap == "Group":
                    for n in _names:
                        if n not in scene_groups:
                            scene_groups.append(n)
                    _anchor_map["Group"] = set(scene_groups)
                if _names:
                    log.info(f"{_DEBUG}relevance dispatcher: {_st_cap} +{len(_names)} {sorted(_names)}{_RESET}")

        return scene_characters, scene_elements, scene_groups

    def _assemble_subjects(
        self,
        result,
        context_to_search: str,
        current_scene: dict,
        scene_characters: list,
        scene_elements: list,
        scene_groups: list,
        unified_result: dict,
    ) -> None:
        """Build every subject payload on result from the scene anchors and the
        unified relevance aggregation."""
        unified_chars = list(unified_result.get("character", {}).keys())
        unified_groups = list(unified_result.get("group", {}).keys())
        unified_events = list(unified_result.get("event", {}).keys())
        unified_elements = unified_result.get("element", {})

        def _safe_subject(label: str, fn):
            try:
                return fn()
            except Exception as e:
                log.error(f"{_ERROR}retrieve_context: {label} extraction failed ({type(e).__name__}: {e}); continuing with partial subject.{_RESET}")
                traceback.print_exc()
                return None

            # Scene characters are always included; graph adds extras
            base_chars = [c for c in scene_characters if c]
            extra_chars = [c for c in unified_chars if c not in base_chars]
            all_chars = base_chars + extra_chars
            result.subjects[SUBJECTS.key_for_struct('Character')] = _safe_subject(
                SUBJECTS.key_for_struct('Character'),
                lambda: self._get_all_relevant_character_relationships(all_chars),
            ) or {}
            log.info(f"{_DEBUG}characters retrieved: type={type(result.subjects.get(SUBJECTS.key_for_struct('Character'), {})).__name__}, count: {len(result.subjects.get(SUBJECTS.key_for_struct('Character'), {}).get('entries', {})) if result.subjects.get(SUBJECTS.key_for_struct('Character')) else 0}{_RESET}")
            # Scene groups are always included; graph adds extras
            base_groups = [g for g in scene_groups if g]
            extra_groups = [g for g in unified_groups if g not in base_groups]
            all_groups = base_groups + extra_groups
            groups_entries = self._get_entries(self.subject(SUBJECTS.key_for_struct('Group')), "Group")
            result.subjects[SUBJECTS.key_for_struct('Group')] = _safe_subject(
                SUBJECTS.key_for_struct('Group'),
                lambda: {"entries": {g: groups_entries.get(g, {}) for g in all_groups}},
            ) or {}
            log.info(f"{_DEBUG}groups retrieved: type={type(result.subjects.get(SUBJECTS.key_for_struct('Group'), {})).__name__}, count: {len(result.subjects.get(SUBJECTS.key_for_struct('Group'), {})) if result.subjects.get(SUBJECTS.key_for_struct('Group')) else 0}{_RESET}")
            _MAX_CONTEXT_ELEMENTS = 25
            def _graph_scored_elements():
                entries = self.subject(SUBJECTS.key_for_struct('Element')).get("entries", {})
                # Scene elements are always included (they're directly present)
                base = {n for n in scene_elements if n in entries}
                # Graph-scored elements add relevance beyond the scene
                extras = []
                if unified_elements:
                    ranked = sorted(unified_elements.items(), key=lambda x: x[1], reverse=True)
                    extras = [n for n, _ in ranked if n not in base and n in entries]
                # Scene elements first, then graph-scored extras, capped
                selected = list(base) + extras[:_MAX_CONTEXT_ELEMENTS - len(base)]
                if not selected:
                    return {"entries": {}}
                return {"entries": {n: entries[n] for n in selected}}
            result.subjects[SUBJECTS.key_for_struct('Element')] = _safe_subject(
                SUBJECTS.key_for_struct('Element'),
                _graph_scored_elements,
            ) or {}
            log.info(f"{_DEBUG}elements retrieved: type={type(result.subjects.get(SUBJECTS.key_for_struct('Element'), {})).__name__}, count: {len(result.subjects.get(SUBJECTS.key_for_struct('Element'), {}).get('entries', {})) if result.subjects.get(SUBJECTS.key_for_struct('Element')) else 0}{_RESET}")

            scenes = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", "scenes", {}) or {}
            events = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", "events", {}) or {}
            offscreen = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", "offscreen", {}) or {}
            events_dict = {**scenes, **events, **offscreen}
            events_selected = _safe_subject(
                SUBJECTS.archive_key(),
                lambda: self._select_relevant_events(
                    context_to_search, scene_characters,
                    result.subjects.get(SUBJECTS.key_for_struct('Group'), {}), current_scene,
                ),
            ) or {}
            # Union with the graph-aggregation picks so edges never drop a
            # relevant stored event, but the data-driven selection is primary.
            if isinstance(events_selected, dict):
                cat_of: dict[str, str] = {}
                for _cat, _src in (("scenes", scenes), ("events", events), ("offscreen", offscreen)):
                    if isinstance(_src, dict):
                        for k in _src:
                            cat_of[k] = _cat
                for e in unified_events:
                    if e in events_selected.get("entries", {}) or e not in events_dict or not isinstance(events_dict[e], dict):
                        continue
                    _cat = cat_of.get(e)
                    if not _cat:
                        continue
                    events_selected.setdefault(_cat, {})[e] = events_dict[e]
                    events_selected["entries"][e] = events_dict[e]
            result.subjects[SUBJECTS.archive_key()] = events_selected
            # Uncapped bucketed view for boundary/scene-key consumers (the capped
            # ``events`` block must not lose far-away archived scenes to them).
            full_chapters = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", "chapters", {}) or {}
            result.events_full = {
                "offscreen": offscreen, "scenes": scenes, "events": events,
                "chapters": full_chapters if isinstance(full_chapters, list) else (list(full_chapters.values()) if isinstance(full_chapters, dict) else []),
            }
            log.info(f"{_DEBUG}events retrieved: selected={len(events_selected.get('entries', {}))}/{len(events_dict)} ({list(events_selected.get('entries', {}))[:3]}...){_RESET}")

            if self.subject(SUBJECTS.key_for_struct('Arc')):
                result.subjects[SUBJECTS.key_for_struct('Arc')] = _safe_subject(SUBJECTS.key_for_struct('Arc'), lambda: self.subject(SUBJECTS.key_for_struct('Arc'))) or {}
                log.info(f"{_DEBUG}arcs retrieved: type={type(result.subjects.get(SUBJECTS.key_for_struct('Arc'), {})).__name__}, count: {len(result.subjects.get(SUBJECTS.key_for_struct('Arc'), {})) if result.subjects.get(SUBJECTS.key_for_struct('Arc')) else 0}{_RESET}")
                  
            if self.subject(SUBJECTS.key_for_struct('KnowledgeItem')):
                result.subjects[SUBJECTS.key_for_struct('KnowledgeItem')] = _safe_subject(SUBJECTS.key_for_struct('KnowledgeItem'), lambda: self.subject(SUBJECTS.key_for_struct('KnowledgeItem'))) or {}
                log.info(f"{_DEBUG}knowledge retrieved: type={type(result.subjects.get(SUBJECTS.key_for_struct('KnowledgeItem'), {})).__name__}, count: {len(result.subjects.get(SUBJECTS.key_for_struct('KnowledgeItem'), {}).get('entries', result.subjects.get(SUBJECTS.key_for_struct('KnowledgeItem'), {}))) if result.subjects.get(SUBJECTS.key_for_struct('KnowledgeItem')) else 0}{_RESET}")

            chapters_data = self._get_field_value(self.subject(SUBJECTS.archive_key()), "Event", "chapters", {})
            if chapters_data:
                result.subjects["chapters"] = _safe_subject("chapters", lambda: chapters_data) or {}
                log.info(f"{_DEBUG}chapters retrieved: type={type(result.subjects.get('chapters', {})).__name__}, count: {len(result.subjects.get('chapters', {})) if result.subjects.get('chapters') else 0}{_RESET}")

            # 3c: per-entity 'current state' annotation. Entries are copied so the
            # stored JSON is never polluted; each entry gains a `_recent_state`
            # line (rendered by the format templates) = the freshest story
            # fragment mentioning the entity.
            try:
                recent_names = [str(n) for n in scene_characters + scene_elements]
                recent_map = self._recent_state_map(recent_names)
                if recent_map:
                    for subject_key in (SUBJECTS.key_for_struct('Character'), SUBJECTS.key_for_struct('Element'), SUBJECTS.key_for_struct('Group')):
                        subj = result.subjects.get(subject_key, {})
                        entries = subj.get("entries") if isinstance(subj, dict) else None
                        if not isinstance(entries, dict):
                            continue
                        for ename, edata in list(entries.items()):
                            rs = recent_map.get(str(ename))
                            if rs and isinstance(edata, dict) and "_recent_state" not in edata:
                                edata = dict(edata)
                                edata["_recent_state"] = rs
                                entries[ename] = edata
            except Exception as _e:
                log.error(f"{_ERROR}recent-state annotation failed: {_e}{_RESET}")
                traceback.print_exc()

    def _collect_messages(
        self,
        context_to_search: str,
        last_x_messages: list[str],
        current_scene: dict,
        current_context: str,
    ) -> tuple[list, list]:
        """Anchor-based semantic message retrieval, deduplicated in order."""
        _anchors = self._build_retrieval_anchors(
            context_to_search, last_x_messages, current_scene, self.rag_anchor_count
        )
        semantic_messages, semantic_metadata = self._fanout_query_messages(
            _anchors, n_results=5, current_context=current_context, last_x_messages=last_x_messages
        )  # Semantic search (fan-out)

        all_messages = []
        all_metadata = []
        for i, msg in enumerate(semantic_messages):
            if msg not in all_messages:
                all_messages.append(msg)
                all_metadata.append(semantic_metadata[i] if i < len(semantic_metadata) else {})
        return all_messages, all_metadata

    def retrieve_context(self, current_context: str, last_x_messages: list[str]) -> RetrievalContext:
        """Main method to retrieve all relevant context based on current state."""
        result = RetrievalContext(subjects={SUBJECTS.world_info_key(): self.subject(SUBJECTS.world_info_key())})
        current_scene = self.get_current_scene()
        result.current_scene = current_scene

        context_to_search = current_context + "\n" + "\n".join(last_x_messages)
        scene_characters, scene_elements, scene_groups = self._collect_scene_entities(
            result, current_scene, context_to_search
        )

        try:
            log.info(f"{_DEBUG}retrieve_context try block starting. general_info type: {type(result.subjects.get(SUBJECTS.world_info_key(), {}))}, is empty: {not result.subjects.get(SUBJECTS.world_info_key(), {})}{_RESET}")
            log.info(f"{_DEBUG}scene_characters to look up: {scene_characters}{_RESET}")
            log.info(f"{_DEBUG}scene_elements to look up: {scene_elements}{_RESET}")
            log.info(f"{_DEBUG}self.subject(SUBJECTS.key_for_struct('Character')) keys: {list(self.subject(SUBJECTS.key_for_struct('Character')).keys()) if self.subject(SUBJECTS.key_for_struct('Character')) else 'empty'}{_RESET}")

            _r10 = self._r10_anchor_seeds(context_to_search)
            if _r10:
                for c in _r10.get("characters", ()):  # seeds join the base set, so the
                    if c not in scene_characters:      # graph traversal starts from them
                        scene_characters.append(c)
                for e in _r10.get("elements", ()):
                    if e not in scene_elements:
                        scene_elements.append(e)
            initial_entities = {"Character": set(scene_characters), "Element": set(scene_elements)}
            all_data = {
                "Character": self.subject(SUBJECTS.key_for_struct('Character')),
                "Group": self.subject(SUBJECTS.key_for_struct('Group')),
                "Event": self.subject(SUBJECTS.archive_key()),
                "Element": self.subject(SUBJECTS.key_for_struct('Element')),
            }
            decay_config = DecayConfig()
            unified_result = self._unified_entity_aggregation(
                initial_entities, all_data,
                importance_threshold=decay_config.final_threshold,
                max_depth=decay_config.max_depth,
                decay_config=decay_config,
            )
            result.relevant_entities = unified_result
            self._assemble_subjects(
                result, context_to_search, current_scene, scene_characters,
                scene_elements, scene_groups, unified_result,
            )
            result.character_status, result.character_milestones = self._get_all_relevant_status_and_milestones(
                scene_characters, self.subject(SUBJECTS.key_for_struct('Group')), self.subject(SUBJECTS.key_for_struct('Character')), self.subject(SUBJECTS.archive_key()), current_scene
            )
            log.info(f"{_DEBUG}character_status retrieved: {type(result.character_status)}, count: {len(result.character_status) if result.character_status else 0}{_RESET}")
            log.info(f"{_DEBUG}character_milestones retrieved: {type(result.character_milestones)}, count: {len(result.character_milestones) if result.character_milestones else 0}{_RESET}")

            result.messages, result.messages_metadata = self._collect_messages(
                context_to_search, last_x_messages, current_scene, current_context
            )

        except Exception as e:
            log.error(f"{_ERROR}EXCEPTION in retrieve_context: {str(e)}{_RESET}")
            log.error(f"{_ERROR}general_info is: {result.subjects.get(SUBJECTS.world_info_key(), {})}{_RESET}")
            traceback.print_exc()

        return result


from .message_chunker import MessageChunker  # re-export (summarizer imports it from here)
from ...utils.log import log
from ...utils.subject_names import struct_for
