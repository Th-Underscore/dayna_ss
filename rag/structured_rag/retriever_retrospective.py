from __future__ import annotations
from typing import TYPE_CHECKING

import json
import time
import re
from dataclasses import dataclass, field
from pathlib import Path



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
    _RESET,
    _DEBUG,
    _WARNING,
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


class RetrieverRetrospectiveMixin:
    def _create_entity_patterns(self, subject_type: str) -> tuple[dict[str, re.Pattern], dict[str, str]]:
        """Create regex name patterns for a subject type (generic).

        Collects names from JSON entries and (if available) entity-graph
        nodes of the matching type. Builds whole-word patterns (\b
        boundaries) over the full name, first token, last token, and any
        declared aliases. Returns (patterns, alias_map) where alias_map
        maps lowercase alias → canonical name.
        """
        patterns: dict[str, re.Pattern] = {}
        alias_map: dict[str, str] = {}

        desc = SUBJECTS.get(SUBJECTS.key_for_struct(subject_type) or "")
        data = self.subject(desc.key) if desc is not None else {}
        entries = self._get_entries(data, subject_type)
        entity_type = desc.entity_type if desc is not None else subject_type.lower()

        # Names: JSON entries first, then any graph-only names
        names = list(entries.keys())
        if self.entity_graph:
            graph_nodes = self.entity_graph.get_nodes_by_type(entity_type)
            for node in graph_nodes:
                if node.name not in names:
                    names.append(node.name)

        # The LLM cross-links entities through aliases (and self-links) despite
        # the placeholder warning naming that exact misuse. Registering such an
        # alias would make the real entity's own name resolve to this entry,
        # shadowing resolution — so an alias that is a known entry key, or this
        # entry's own key, is not treated as an alias.
        entry_keys = {_alias_key(n) for n in names}
        for name in names:
            tokens = name.split()
            alternatives = [re.escape(name)]
            if len(tokens) > 1:
                alternatives.append(re.escape(tokens[0]))
                alternatives.append(re.escape(tokens[-1]))
            entry = entries.get(name, {})
            if not isinstance(entry, dict):
                entry = {}
            own_key = _alias_key(name)
            for alias in self._get_field_value(entry, subject_type, "aliases", []):
                alias_key = _alias_key(alias)
                if alias and alias_key and alias_key != own_key and alias_key not in entry_keys:
                    alternatives.append(re.escape(alias))
                    alias_map[alias.lower()] = name
            patterns[name] = re.compile(
                "(" + "|".join(f"\\b{a}\\b" for a in alternatives) + ")",
                flags=re.IGNORECASE,
            )
        return patterns, alias_map

    def _extract_entity_names(
        self,
        patterns: dict[str, re.Pattern],
        alias_map: dict[str, str],
        text: str,
    ) -> list[str]:
        """Extract canonical entity names from text (generic).

        Uses pre-compiled patterns for primary matching, then resolves
        any alias hits to their canonical name.
        """
        found: set[str] = set()
        for name, pattern in patterns.items():
            if pattern.search(text):
                found.add(name)
        for alias, canonical in alias_map.items():
            if re.search(r'\b' + re.escape(alias) + r'\b', text, flags=re.IGNORECASE):
                found.add(canonical)
        return list(found)

    @classmethod
    def _r10_ngrams(cls, text: str) -> set[tuple[str, ...]]:
        """2-3 token phrases with >=2 content words: a bare unigram ('trial')
        matches whole unrelated units, while a phrase ('ashen gate') is a real anchor."""
        toks = [t for t in cls._R10_WORD.findall(text.casefold()) if len(t) >= 3]
        grams = set()
        for n in (2, 3):
            for i in range(len(toks) - n + 1):
                g = tuple(toks[i:i + n])
                if sum(t not in cls._R10_STOP for t in g) >= 2:
                    grams.add(g)
        return grams

    def _r10_archival_units(self) -> list[tuple[str, int, int, dict]]:
        """(name, start_msg, end_msg, entry) for every archival unit with a
        message range. Containers are discovered from the loaded events/arcs
        data itself, so new buckets need no code change here."""
        units: list[tuple[str, int, int, dict]] = []
        containers = []
        if isinstance(self.subject(SUBJECTS.archive_key()), dict):
            containers.extend(v for v in self.subject(SUBJECTS.archive_key()).values() if isinstance(v, dict))
        _arcs_data = self.subject(SUBJECTS.key_for_struct('Arc'))
        arcs = _arcs_data.get("entries", _arcs_data) if isinstance(_arcs_data, dict) else None
        if isinstance(arcs, dict):
            containers.append(arcs)
        for bucket in containers:
            for name, entry in bucket.items():
                if str(name).startswith("_") or not isinstance(entry, dict):
                    continue
                s = self._r10_node_idx((entry.get("start") or {}).get("_message_node"))
                e = self._r10_node_idx((entry.get("end") or {}).get("_message_node"))
                if s is None or e is None:
                    continue
                units.append((str(name), s, e, entry))
        return units

    @staticmethod
    def _r10_node_idx(node) -> int | None:
        if not node:
            return None
        try:
            return int(str(node).split("_")[0])
        except (ValueError, IndexError):
            return None

    def _r10_chunk_nodes(self) -> list[tuple]:
        """Verbatim chunk nodes covering the whole run.

        The in-memory index is only populated after this turn's chunks are
        stored, and each session's persisted index is rebuilt from that turn's
        own message window -- so neither source alone holds the full history.
        Return (node, metadata) pairs from the in-memory index unioned with the
        persisted per-session docstores, deduped by (message_idx, is_summary).
        """
        out = []
        seen: set[tuple[int, bool]] = set()
        docs = getattr(getattr(self.chunker, "index", None), "docstore", None)
        in_mem = list(getattr(docs, "docs", {}).values()) if docs is not None else []
        storage_dir = getattr(self.chunker, "storage_dir", None)
        persisted: list[Path] = []
        # Hoisted docstore (storage_dir at the history root) is already in the
        # chunker's in-memory index; only per-message copies need the glob.
        if storage_dir and Path(storage_dir).parent != self.history_path.parent:
            seed_dir = Path(storage_dir).parent.parent
            persisted = sorted(seed_dir.glob("*/message_index/docstore.json"))
        for node, meta in self._r10_node_meta(in_mem) + [
            (n, m) for p in persisted for n, m in self._r10_file_nodes(p)
        ]:
            i = meta.get("message_idx")
            if not isinstance(i, int):
                continue
            key = (i, bool(meta.get("is_summary")))
            if key in seen:
                continue
            seen.add(key)
            out.append((node, meta))
        return out

    @staticmethod
    def _r10_node_meta(nodes: list) -> list:
        """(node, metadata) pairs from live TextNode objects or serialized dicts."""
        pairs = []
        for node in nodes:
            meta = getattr(node, "metadata", None)
            if isinstance(node, dict):
                meta = meta or (node.get("__data__") or {}).get("metadata")
            pairs.append((node, meta or {}))
        return pairs

    @staticmethod
    def _r10_file_nodes(path: Path) -> list:
        """(node, metadata) pairs from one persisted docstore file."""
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        nodes = loaded.get("docstore/data") or loaded.get("docs") or {}
        return RetrieverRetrospectiveMixin._r10_node_meta(
            [n for n in nodes.values() if isinstance(n, dict)]
        )

    def _r10_anchor_seeds(self, context: str) -> dict[str, set[str]] | None:
        """Names recovered by reading the message ranges of archival units the
        query anchors to. Returns {'characters': {...}, 'elements': {...}} or
        None when the gate (>= _R10_MIN_UNITS resolved units) does not open."""
        if self.chunker is None:
            return None
        _t0 = time.perf_counter()
        try:
            units = self._r10_archival_units()
            qg = self._r10_ngrams(context)
            hits = []
            for name, s, e, entry in units:
                aliases = entry.get("aliases") or []
                if not isinstance(aliases, (list, tuple)):
                    aliases = []
                hay = [name, entry.get("title"), entry.get("formal_name"), *aliases]
                ug = set()
                for h in hay:
                    if isinstance(h, str):
                        ug |= self._r10_ngrams(h)
                if ug & qg:
                    hits.append((name, s, e))
            # Only units that ENDED before the current scene began: the current
            # scene's own text is already in context, so re-reading it is pure cost.
            cs = getattr(self, "current_scene", None) or {}
            cs_start = self._r10_node_idx((cs.get("start") or {}).get("_message_node"))
            if cs_start is not None:
                hits = [h for h in hits if max(h[1], h[2]) < cs_start]
            if len(hits) < _R10_MIN_UNITS:
                return None
            lo = min(min(s, e) for _, s, e in hits)
            hi = max(max(s, e) for _, s, e in hits)
            if hi - lo > _R10_MAX_RANGE:
                return None
            text_parts = []
            for node, meta in self._r10_chunk_nodes():
                i = meta.get("message_idx")
                if not isinstance(i, int) or not (lo <= i <= hi):
                    continue
                if meta.get("is_summary"):
                    continue
                text = getattr(node, "text", None)
                if text is None and isinstance(node, dict):
                    text = (node.get("__data__") or {}).get("text")
                if text:
                    text_parts.append(str(text))
            if not text_parts:
                return None
            text = "\n".join(text_parts)
            found: dict[str, set[str]] = {"characters": set(), "elements": set()}
            for subj in ("Character", "Element"):
                names = self._extract_entity_names(
                    self._entity_patterns.get(subj, {}),
                    self._entity_alias_maps.get(subj, {}),
                    text,
                )
                if names:
                    found["characters" if subj == "Character" else "elements"].update(names)
            for subj, already in (("Character", found["characters"]), ("Element", found["elements"])):
                pool = list(self._get_entries(
                    self.subject(SUBJECTS.key_for_struct('Character')) if subj == "Character" else self.subject(SUBJECTS.key_for_struct('Element')), subj
                ).keys())
                extra = self._semantic_entity_fallback(text, already, pool)
                if extra:
                    found["characters" if subj == "Character" else "elements"].update(extra)
            found = {k: v for k, v in found.items() if v}
            if not found:
                return None
            _ms = (time.perf_counter() - _t0) * 1000
            log.info(f"{_DEBUG}R10 retrospective: {len(hits)} units anchored, range {lo}-{hi}, +{ {k: len(v) for k, v in found.items()} } in {_ms:.0f}ms{_RESET}")
            return found
        except Exception as e:
            log.warning(f"{_WARNING}R10 retrospective scan failed ({type(e).__name__}: {e}); skipping{_RESET}")
            return None

    def _semantic_entity_fallback(
        self, text: str, known_names: set[str], all_names: list[str],
    ) -> list[str]:
        """Semantic fallback for entity resolution.

        Encodes the search text and each unmatched entity name with the
        shared embedding model, then returns names whose cosine similarity
        exceeds _SEMANTIC_ENTITY_THRESHOLD. Only considers names NOT
        already in known_names (the regex stage's results).

        Returns an empty list if the embed model is unavailable.
        """
        unmatched = [n for n in all_names if n not in known_names]
        if not unmatched:
            return []

        try:
            from .message_chunker import MessageChunker
            embed_model = MessageChunker._embed_model
            if embed_model is None:
                return []
            # HuggingFaceEmbedding wraps a SentenceTransformer in ._model
            sf_model = embed_model._model
            text_emb = sf_model.encode(text, normalize_embeddings=True)
            name_embs = sf_model.encode(unmatched, normalize_embeddings=True)
            # Cosine similarity (vectors are already normalized → dot product)
            sims = name_embs @ text_emb
            matched = []
            for name, sim in zip(unmatched, sims):
                if sim >= self._SEMANTIC_ENTITY_THRESHOLD:
                    matched.append(name)
            return matched
        except Exception:
            return []

