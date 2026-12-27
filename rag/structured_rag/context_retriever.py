from __future__ import annotations
from typing import TYPE_CHECKING

import json
import jsonc
import re
from dataclasses import dataclass, field
from pathlib import Path
import traceback
from os import PathLike

from ...utils.schema_parser import SchemaWrapper
from ...utils.subject_names import SUBJECTS, entries_of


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
    # Cast names from current_scene `who` that resolve to no entry key, keyed by
    # subject name. The writer's current-scene block marks them so a provisional
    # referent is visible as such instead of reading like a stored entry.
    cast_provisional: dict[str, list[str]] = field(default_factory=dict)

    def trim_to_budget(self, budget_chars: int) -> int:
        """Drop the lowest-relevance entry from the largest subject until the
        serialized subjects fit `budget_chars`.

        Last resort after the per-subject caps: scene-cast anchors, the current
        scene and the world-info subject are never dropped. Returns the number of
        entries dropped.
        """
        def _dump(obj) -> int:
            return len(json.dumps(obj, default=str))

        protected = {k: set(v) for k, v in (self.scene_entities or {}).items()}
        dropped = 0
        while _dump(self.subjects) > budget_chars:
            best_key, best_size, best_names = None, -1, []
            for key, data in self.subjects.items():
                if key in (SUBJECTS.world_info_key(), SUBJECTS.scene_key()):
                    continue
                entries = entries_of(data)
                if not isinstance(entries, dict):
                    continue
                names = [n for n in entries if n not in protected.get(key, ())]
                if not names:
                    continue
                size = _dump(entries)
                if size > best_size:
                    best_key, best_size, best_names = key, size, names
            if best_key is None:
                break
            desc = SUBJECTS.get(best_key)
            scores = self.relevant_entities.get(desc.entity_type, {}) if desc else {}
            importance_field = desc.field("importance", "importance") if desc else "importance"
            subject_data = self.subjects[best_key]
            entries = entries_of(subject_data)
            if not isinstance(entries, dict):
                break

            def _own(name: str) -> float:
                entry = entries.get(name)
                if isinstance(entry, dict):
                    imp = entry.get(importance_field)
                    if isinstance(imp, dict) and isinstance(imp.get("score"), (int, float)):
                        return float(imp["score"])
                return 0.0

            victim = min(best_names, key=lambda n: (scores.get(n, 0.0), _own(n)))
            old = entries.pop(victim, None)
            if isinstance(subject_data.get("entries"), dict):
                copied = dict(subject_data)
                copied["entries"] = dict(entries)
                self.subjects[best_key] = copied
            dropped += 1
            log.info(
                f"{_DEBUG}context budget: dropped '{victim}' from '{best_key}' "
                f"(relevance {scores.get(victim, 0.0):.1f}, {_dump(old)} chars, "
                f"total {_dump(self.subjects)} chars){_RESET}"
            )
        if dropped:
            log.info(f"{_DEBUG}context budget: dropped {dropped} entry(ies) to fit {budget_chars} chars{_RESET}")
        return dropped


# Message ranking is by similarity (see `query_messages`): the live recent-dialogue
# window is excluded from the candidate pool because it is already rendered verbatim.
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
            _size = len(entries_of(_data))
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
        persist_mi_copies = True
        if summarizer is not None:
            persist_mi_copies = bool(summarizer.config.get("persist_message_index_copies", True))
        try:
            self.chunker = MessageChunker(history_path, self.subjects, summarizer=summarizer, use_llm_for_speakers=self.use_llm_for_speakers, persist_message_index_copies=persist_mi_copies)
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
        return dict(entries_of(self.subject(key)))

    def archive_buckets(self) -> dict:
        """Archive container buckets (name -> stored value) declared by the descriptor."""
        desc = SUBJECTS.get(SUBJECTS.archive_key())
        data = self.subject(SUBJECTS.archive_key())
        entry = SUBJECTS.entry_struct_for(SUBJECTS.archive_key())
        return {
            bucket: self._get_field_value(data, entry, bucket, None)
            for bucket in (desc.archive_buckets if desc else ())
        }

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

    # Relevance scores are only meaningful as a selection signal once they cover more
    # than a sliver of the subject; below these floors the subject is kept whole.
    _MIN_SCORED_ENTRIES = 2
    _MIN_SCORED_SHARE = 0.25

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
        for bd in self.archive_buckets().values():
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

        def _mentioned_names(text: str) -> list[str]:
            names: list[str] = []
            for desc in SUBJECTS.cast_subjects():
                for name in self._extract_entity_names(
                    self._entity_patterns.get(desc.entry, {}),
                    self._entity_alias_maps.get(desc.entry, {}),
                    text,
                ):
                    if name not in names:
                        names.append(name)
            return names

        mentioned = _mentioned_names(recent_text) or _mentioned_names(context)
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
            who = SUBJECTS.scene_who(current_scene)
            _raw_names: list[str] = []
            for desc in SUBJECTS.cast_subjects():
                if not desc.seed:
                    continue
                bucket = who.get(desc.key)
                items = bucket.values() if isinstance(bucket, dict) else (bucket or [])
                for c in items:
                    if isinstance(c, dict) and c.get("name"):
                        _raw_names.append(c["name"])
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
        exclude_idxs: set[int] | None = None,
    ) -> tuple[list[str], list[dict]]:
        """Fan out over N short anchor queries, pool, dedup, and rank by similarity.

        Each anchor is queried independently (each a discriminative vector within the
        384-token window); the pooled candidates are deduped by message_idx (summary
        node preferred) and ranked by similarity score, with messages already in the
        recent-dialogue window dropped. If no anchors are available, falls back to
        the legacy single-blob path so we never do worse than before.
        """
        anchors = [a for a in (anchors or []) if a and a.strip()]
        if not anchors:
            # No deterministic anchors available — legacy single-blob fallback.
            if current_context is not None:
                docs, metas, _scores = self.query_messages(current_context, n_results=n_results, exclude_idxs=exclude_idxs)
                return docs, metas
            return [], []

        # Pool candidates across all anchors.
        pooled: list[tuple[str, dict, float]] = []
        for anchor in anchors:
            try:
                docs, metas, scores = self.query_messages(anchor, n_results=n_results, exclude_idxs=exclude_idxs)
            except Exception:
                continue
            pooled.extend(zip(docs, metas, scores))

        if not pooled:
            return [], []

        messages, metadata, _scores = self._rank_message_candidates(pooled, n_results)
        return messages, metadata

    @staticmethod
    def _rank_message_candidates(
        pooled: list[tuple[str, dict, float]], n_results: int
    ) -> tuple[list[str], list[dict], list[float]]:
        """Dedupe by message_idx (summary node preferred) and rank by similarity.

        The similarity score is the vector score (higher = closer). One entry per
        message: a summary node beats a raw chunk of the same message.
        """
        def _idx(meta: dict) -> int:
            v = (meta or {}).get("message_idx")
            return v if isinstance(v, int) and v >= 0 else -1

        best: dict[int, tuple[float, int, str, dict]] = {}
        unindexed: list[tuple[float, str, dict]] = []
        for doc, meta, score in pooled:
            meta = meta or {}
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 0.0
            idx = _idx(meta)
            if idx < 0:
                unindexed.append((score, str(doc), meta))
                continue
            is_summary = 1 if meta.get("is_summary") else 0
            prev = best.get(idx)
            if prev is None or (is_summary, score) > (prev[1], prev[0]):
                best[idx] = (score, is_summary, str(doc), meta)

        ranked = sorted(best.values(), key=lambda t: (-t[0], -t[1], t[3].get("message_idx", 0)))
        chosen = [(doc, meta, score) for score, _sum, doc, meta in ranked[:n_results]]
        for score, doc, meta in sorted(unindexed, key=lambda t: -t[0])[: max(0, n_results - len(chosen))]:
            chosen.append((doc, meta, score))
        return [c[0] for c in chosen], [c[1] for c in chosen], [c[2] for c in chosen]

    def query_messages(
        self, query: str, n_results: int = 5, exclude_idxs: set[int] | None = None
    ) -> tuple[list[str], list[dict], list[float]]:
        """Query message chunks with semantic search.

        Drops messages in `exclude_idxs` (the live recent-dialogue window, already
        rendered verbatim in the prompt) and returns the most similar remaining
        messages, one per message_idx with the summary node preferred. Each message
        owns ~10-20 chunk nodes, so the candidate pool is grown until enough distinct
        out-of-window messages surface.

        Returns:
            tuple of (messages, metadata, scores)
        """
        if self.chunker is None:
            return [], [], []
        exclude = exclude_idxs or set()
        try:
            def _idx(meta: dict) -> int:
                v = (meta or {}).get("message_idx")
                return v if isinstance(v, int) and v >= 0 else -1

            pool_k = max(n_results * 6, 30) + len(exclude)
            docs: list = []
            metas: list = []
            scores: list = []
            for _attempt in range(4):
                results = self.chunker.query_similar(query, n_results=pool_k)
                docs = results.get("documents", []) or []
                metas = results.get("metadatas", []) or []
                scores = results.get("distances", []) or []
                if not docs:
                    return [], [], []
                found = {_idx(m) for m in metas if _idx(m) >= 0 and _idx(m) not in exclude}
                if len(found) >= n_results or len(docs) < pool_k:
                    break
                pool_k *= 2

            pooled: list[tuple[str, dict, float]] = []
            for doc, meta, score in zip(docs, metas, scores):
                if _idx(meta) in exclude:
                    continue
                pooled.append((str(doc), meta or {}, score))
            if not pooled:
                return [], [], []
            return self._rank_message_candidates(pooled, n_results)
        except Exception as e:
            log.warning(f"{_WARNING}query_messages re-rank failed ({e}); falling back to raw similarity{_RESET}")
            try:
                results = self.chunker.query_similar(query, n_results=n_results)
                return (
                    (results.get("documents", []) or []),
                    (results.get("metadatas", []) or []),
                    (results.get("distances", []) or []),
                )
            except Exception:
                return [], [], []


    def _collect_scene_entities(self, result, current_scene: dict, context_to_search: str) -> dict[str, list[str]]:
        """Scene cast plus mentions, semantic fallback and the relevance dispatcher,
        for every cast subject the schema declares. Populates result.scene_entities
        and returns {subject_key: [names]}."""
        who = SUBJECTS.scene_who(current_scene)
        entities: dict[str, list[str]] = {}
        for desc in SUBJECTS.cast_subjects():
            names: list[str] = []
            for item in who.get(desc.key, []) or []:
                name = item.get("name") if isinstance(item, dict) else item if isinstance(item, str) else None
                if name and name not in names:
                    names.append(name)
            entry_keys = {_alias_key(k) for k in self.subject_entries(desc.key)}
            result.cast_provisional[desc.key] = [n for n in names if _alias_key(n) not in entry_keys]
            mentioned = self._extract_entity_names(
                self._entity_patterns.get(desc.entry, {}),
                self._entity_alias_maps.get(desc.entry, {}),
                context_to_search,
            )
            for name in mentioned:
                if name not in names:
                    names.append(name)
            all_names = list(self.subject_entries(desc.key).keys())
            semantic = self._semantic_entity_fallback(context_to_search, set(names), all_names)
            for name in semantic:
                if name not in names:
                    names.append(name)
            if semantic:
                log.info(f"{_DEBUG}semantic entity fallback: +{len(semantic)} {desc.key} {semantic}{_RESET}")
            entities[desc.key] = names
            result.scene_entities[desc.key] = set(names)

        # Dedup guards make this a no-op for subjects already fully covered;
        # it adds new signals for the rest.
        if self.retrieval_order:
            anchor_map = {
                desc.entry: set(entities.get(desc.key, []))
                for desc in SUBJECTS.cast_subjects()
                if desc.entry
            }
            for _st in self.retrieval_order:
                _st_cap = struct_for(_st)
                _rel = self._get_relevant_entries(_st_cap, anchor_map, context_to_search)
                if not _rel:
                    continue
                desc = SUBJECTS.get(SUBJECTS.key_for_struct(_st_cap) or "")
                if desc is None:
                    continue
                names = entities.setdefault(desc.key, [])
                for name in _rel:
                    if name not in names:
                        names.append(name)
                anchor_map[_st_cap] = set(names)
                result.scene_entities[desc.key] = set(names)
                log.info(f"{_DEBUG}relevance dispatcher: {_st_cap} +{len(_rel)} {sorted(_rel)}{_RESET}")

        return entities

    def _filter_entries_by_relevance(self, desc, data, unified_result):
        """Keep only entries whose decayed relevance clears the declared threshold."""
        threshold = desc.retrieval.get("importance_threshold")
        entries = entries_of(data)
        if not isinstance(threshold, int) or not isinstance(entries, dict):
            return data, set()
        scores = unified_result.get(desc.entity_type, {})
        if not scores:
            # No relevance signal for this subject (e.g. no `knows` edges yet):
            # filtering on an absent signal would hide the whole subject.
            return data, set()
        scored = sum(1 for name in entries if name in scores)
        if scored < self._MIN_SCORED_ENTRIES or scored < len(entries) * self._MIN_SCORED_SHARE:
            # A map covering only a sliver of the subject is not a relevance signal:
            # every entry it does not mention scores 0.0 by default and would be
            # dropped wholesale (s164: one `knows` edge, 1 of 69 entries rendered).
            log.info(
                f"{_DEBUG}{desc.key}: relevance signal covers {scored} of {len(entries)} "
                f"entries; keeping all{_RESET}"
            )
            return data, set()
        kept = {name: entry for name, entry in entries.items() if scores.get(name, 0.0) >= threshold}
        dropped = set(entries) - set(kept)
        if not dropped:
            return data, set()
        if isinstance(data.get("entries"), dict):
            filtered = dict(data)
            filtered["entries"] = kept
        else:
            filtered = kept
        return filtered, dropped

    @staticmethod
    def _trim_recent(data, count: int):
        """Keep only the freshest `count` records of an archive-shaped payload."""
        if count <= 0:
            return data
        if isinstance(data, list):
            return data[-count:] if len(data) > count else data
        if isinstance(data, dict):
            entries = data.get("entries")
            if isinstance(entries, dict):
                if len(entries) <= count:
                    return data
                trimmed = dict(data)
                trimmed["entries"] = dict(list(entries.items())[-count:])
                return trimmed
            if len(data) <= count:
                return data
            return dict(list(data.items())[-count:])
        return data

    def _relationship_target_types(self, desc, field: str) -> tuple[str, ...]:
        """Entity types a relationship field points at, from the schema's target_type."""
        classes = getattr(self, "schema_classes", None) or {}
        cls = classes.get(desc.entry) if desc.entry else None
        specs = cls.get_relationship_fields() if cls is not None and hasattr(cls, "get_relationship_fields") else {}
        target = (specs.get(field) or {}).get("target_type")
        return (target,) if isinstance(target, str) else tuple(target or ())

    def _prune_dangling_targets(self, result) -> None:
        """Drop relationship targets that do not resolve to a rendered entry of the
        subject their field points at — no `knows: <slug>` naming an unrendered or
        removed entry."""
        rendered: dict[str, set[str]] = {}
        for key, subject in result.subjects.items():
            desc = SUBJECTS.get(key)
            if desc is None or desc.shape != "entries":
                continue
            entries = entries_of(subject)
            if isinstance(entries, dict):
                rendered[key] = set(entries)
        removed = 0
        for desc in SUBJECTS.cast_subjects():
            entries = entries_of(result.subjects.get(desc.key, {}))
            if not isinstance(entries, dict):
                continue
            allowed_by_field: dict[str, set[str]] = {}
            for field in desc.relationship_fields:
                # Only fields whose every declared target type is a rendered entries
                # subject can be judged; archive buckets and untyped targets stay.
                target_keys = [SUBJECTS.key_for_entity_type(t) for t in self._relationship_target_types(desc, field)]
                if not target_keys or any(k not in rendered for k in target_keys):
                    continue
                allowed_by_field[field] = set().union(*(rendered[k] for k in target_keys))
            for entry in entries.values():
                if not isinstance(entry, dict):
                    continue
                for field, allowed in allowed_by_field.items():
                    rels = entry.get(field)
                    if not isinstance(rels, dict):
                        continue
                    for target in list(rels):
                        if target not in allowed:
                            rels.pop(target, None)
                            removed += 1
        if removed:
            log.info(f"{_DEBUG}relationship filter: dropped {removed} unrendered target(s){_RESET}")

    def _annotate_entry_stances(self, result, scene_entities: dict) -> None:
        """Attach `_stance` to entries other subjects point at through a relationship
        field: who in the scene holds which stance, and who is unaware of the entry."""
        cast = list(SUBJECTS.cast_subjects())
        index: dict[str, dict] = {}
        for desc in SUBJECTS.all():
            entries = entries_of(result.subjects.get(desc.key, {}))
            if isinstance(entries, dict) and entries and desc.shape == "entries":
                index[desc.key] = entries
        stances: dict[str, dict[str, dict[str, set[str]]]] = {}
        holders: dict[str, set[str]] = {}
        for desc in cast:
            entries = entries_of(result.subjects.get(desc.key, {}))
            if not isinstance(entries, dict):
                continue
            for field in desc.relationship_fields:
                for holder, entry in entries.items():
                    rels = entry.get(field) if isinstance(entry, dict) else None
                    if not isinstance(rels, dict):
                        continue
                    for target, payload in rels.items():
                        if isinstance(payload, str):
                            stance = payload
                        elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
                            stance = str(payload[0].get("relation") or "")
                        else:
                            stance = ""
                        if not stance:
                            continue
                        for key, target_entries in index.items():
                            if target in target_entries:
                                stances.setdefault(key, {}).setdefault(target, {}).setdefault(stance, set()).add(holder)
                                holders.setdefault(key, set()).add(desc.key)
                                break
        if not stances:
            return
        # Comparison keys for cast names: a mention spelled differently from the
        # entry key ('Examiner' vs 'the Examiner') collapses onto the entry key.
        canonical: dict[str, dict[str, str]] = {
            key: {_alias_key(name): name for name in entries if _alias_key(name)}
            for key, entries in index.items()
        }
        for key, per_entry in stances.items():
            # Only the subjects that can hold a stance on this one count as aware/unaware.
            cast_names: dict[str, str] = {}
            for cast_key in holders.get(key, ()):
                lookup = canonical.get(cast_key, {})
                for name in scene_entities.get(cast_key, []):
                    norm = _alias_key(name)
                    if norm:
                        cast_names.setdefault(norm, lookup.get(norm, name))
            entries = index[key]
            new_entries = {}
            for target, entry in entries.items():
                by_stance = per_entry.get(target)
                if by_stance and isinstance(entry, dict):
                    parts = [f"{st}: {', '.join(sorted(names))}" for st, names in sorted(by_stance.items())]
                    known = {_alias_key(h) for names in by_stance.values() for h in names}
                    unaware = sorted(display for norm, display in cast_names.items() if norm not in known)
                    if unaware:
                        parts.append(f"unaware: {', '.join(unaware)}")
                    copied = dict(entry)
                    copied["_stance"] = " | ".join(parts)
                    new_entries[target] = copied
                else:
                    new_entries[target] = entry
            subject = dict(result.subjects[key])
            if isinstance(subject.get("entries"), dict):
                subject["entries"] = new_entries
            else:
                subject = new_entries
            result.subjects[key] = subject
        log.info(f"{_DEBUG}stance annotation: {sum(len(v) for v in stances.values())} entries{_RESET}")

    def _assemble_subjects(
        self,
        result,
        context_to_search: str,
        current_scene: dict,
        scene_entities: dict[str, list[str]],
        unified_result: dict,
    ) -> None:
        """Build every subject payload on result from the scene anchors and the
        unified relevance aggregation."""
        unified_events = list(unified_result.get("event", {}).keys())

        def _safe_subject(label: str, fn):
            try:
                return fn()
            except Exception as e:
                log.error(f"{_ERROR}retrieve_context: {label} extraction failed ({type(e).__name__}: {e}); continuing with partial subject.{_RESET}")
                traceback.print_exc()
                return None

        # Every cast subject runs the same assembly pipeline: scene anchors,
        # graph-scored extras, graph enrichment of its declared relationship
        # fields, one-hop expansion and its declared cap.
        for desc in SUBJECTS.cast_subjects():
            _unified = unified_result.get(desc.entity_type, {})
            _entries = self.subject_entries(desc.key)
            _assembled, _names = self._assemble_cast_entries(
                desc, scene_entities.get(desc.key, []), list(_unified.keys()), _entries
            )
            result.subjects[desc.key] = _safe_subject(desc.key, lambda: _assembled) or {}
            result.scene_entities[desc.key] = set(_names)
            _count = len(entries_of(result.subjects.get(desc.key, {})))
            log.info(f"{_DEBUG}{desc.key} retrieved: {_count} entries{_RESET}")

        _buckets = self.archive_buckets()
        _dict_buckets = {b: (v if isinstance(v, dict) else {}) for b, v in _buckets.items()}
        events_dict = {k: v for bd in _dict_buckets.values() for k, v in bd.items()}
        events_selected = _safe_subject(
            SUBJECTS.archive_key(),
            lambda: self._select_relevant_events(
                context_to_search, current_scene, extra_events=unified_events
            ),
        ) or {}
        result.subjects[SUBJECTS.archive_key()] = events_selected
        # Uncapped bucketed view for boundary/scene-key consumers (the capped
        # ``events`` block must not lose far-away archived scenes to them).
        result.events_full = {b: (v if isinstance(v, (dict, list)) else {}) for b, v in _buckets.items()}
        log.info(f"{_DEBUG}events retrieved: selected={len(events_selected.get('entries', {}))}/{len(events_dict)} ({list(events_selected.get('entries', {}))[:3]}...){_RESET}")

        # Any remaining entries-shaped subject passes through, filtered by decayed
        # relevance when it declares a threshold (knowledge is selected by who in
        # the scene holds an edge to it).
        for desc in SUBJECTS.all():
            if desc.key in result.subjects or desc.key == SUBJECTS.archive_key():
                continue
            if desc.shape != "entries":
                continue
            data = self.subject(desc.key)
            if not data:
                continue
            if not desc.cast and desc.archive_type and desc.recent:
                data = self._trim_recent(data, desc.recent)
            if not desc.cast and isinstance(desc.retrieval.get("importance_threshold"), int):
                data, _dropped = self._filter_entries_by_relevance(desc, data, unified_result)
            result.subjects[desc.key] = _safe_subject(desc.key, lambda: data) or {}
            _count = len(entries_of(result.subjects.get(desc.key, {})))
            log.info(f"{_DEBUG}{desc.key} retrieved: {_count} entries{_RESET}")

        self._prune_dangling_targets(result)
        self._annotate_entry_stances(result, scene_entities)

        archive_desc = SUBJECTS.archive()
        for bucket in (archive_desc.archive_buckets if archive_desc else ()):
            bucket_data = _buckets.get(bucket)
            if not bucket_data or bucket in result.subjects:
                continue
            selected_bucket = events_selected.get(bucket) if isinstance(events_selected, dict) else None
            if selected_bucket:
                bucket_data = selected_bucket
            _recent_n = archive_desc.recent_for(bucket) if archive_desc else 0
            if _recent_n:
                bucket_data = self._trim_recent(bucket_data, _recent_n)
            result.subjects[bucket] = _safe_subject(bucket, lambda b=bucket_data: b) or {}
            _bcount = len(entries_of(bucket_data)) if isinstance(bucket_data, dict) else len(bucket_data) if isinstance(bucket_data, list) else 0
            log.info(f"{_DEBUG}{bucket} retrieved: type={type(result.subjects.get(bucket, {})).__name__}, count: {_bcount}{_RESET}")

        # 3c: per-entity 'current state' annotation. Entries are copied so the
        # stored JSON is never polluted; each entry gains a `_recent_state`
        # line (rendered by the format templates) = the freshest story
        # fragment mentioning the entity.
        try:
            recent_names = [str(n) for names in scene_entities.values() for n in names]
            recent_map = self._recent_state_map(recent_names)
            if recent_map:
                for subject_key in [desc.key for desc in SUBJECTS.cast_subjects()]:
                    subj = result.subjects.get(subject_key, {})
                    entries = entries_of(subj) if isinstance(subj, dict) else None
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

    @staticmethod
    def _window_indices(last_x_messages: list[str] | None) -> set[int]:
        """Absolute message indices already rendered in the recent-dialogue window.

        `last_x_messages` lines are labelled `§N§ speaker: text` (absolute index), so
        the window is readable from them without threading history through here.
        """
        out: set[int] = set()
        for line in (last_x_messages or []):
            m = re.match(r"\s*§(\d+)§", str(line))
            if m:
                out.add(int(m.group(1)))
        return out

    def _collect_messages(
        self,
        context_to_search: str,
        last_x_messages: list[str],
        current_scene: dict,
        current_context: str,
    ) -> tuple[list, list]:
        """Anchor-based semantic message retrieval, deduplicated in order.

        Messages already in the recent-dialogue window are excluded: they are rendered
        verbatim in the prompt, so serving them again from RAG only duplicates them and
        leaves no room for earlier lines.
        """
        _anchors = self._build_retrieval_anchors(
            context_to_search, last_x_messages, current_scene, self.rag_anchor_count
        )
        semantic_messages, semantic_metadata = self._fanout_query_messages(
            _anchors, n_results=5, current_context=current_context, last_x_messages=last_x_messages,
            exclude_idxs=self._window_indices(last_x_messages),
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
        scene_entities = self._collect_scene_entities(result, current_scene, context_to_search)

        try:
            log.info(f"{_DEBUG}retrieve_context try block starting. general_info type: {type(result.subjects.get(SUBJECTS.world_info_key(), {}))}, is empty: {not result.subjects.get(SUBJECTS.world_info_key(), {})}{_RESET}")
            for _key, _names in scene_entities.items():
                log.info(f"{_DEBUG}scene {_key} to look up: {_names}{_RESET}")

            _r10 = self._r10_anchor_seeds(context_to_search)
            if _r10:
                for desc in SUBJECTS.cast_subjects():
                    names = scene_entities.setdefault(desc.key, [])
                    for name in _r10.get(desc.key, ()):  # seeds join the base set, so the
                        if name not in names:             # graph traversal starts from them
                            names.append(name)
            initial_entities = {
                desc.entity_type: set(scene_entities.get(desc.key, []))
                for desc in SUBJECTS.cast_subjects()
            }
            decay_config = DecayConfig()
            unified_result = self._unified_entity_aggregation(
                initial_entities,
                importance_threshold=decay_config.final_threshold,
                max_depth=decay_config.max_depth,
                decay_config=decay_config,
            )
            result.relevant_entities = unified_result
            self._assemble_subjects(
                result, context_to_search, current_scene, scene_entities, unified_result,
            )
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
