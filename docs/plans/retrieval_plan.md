# DSS Retrieval Plan

Scope: the read side. How stored state and message history become the context the writer sees.

- What DSS stores: `quality_enhancements.md`.
- Speed and call counts: `soak_optimization_plan.md`.
- Engine and UI boundary: `headless_engine_ui_plan.md`.
- How DSS compares with Smart-Memory, TunnelVision and Talemate: `memory_comparisons.md`.

Evidence: a static read of `context_retriever.py`, `entity_graph.py` and `context_engine.py` at `a3c64b4` (2026-11-04), plus the reference systems in `memory_comparisons.md`. There are no retrieval-only measurements yet, which is why R0 comes first.

## 1. Summary

| Item | What | Extra LLM cost | Priority |
|------|------|----------------|----------|
| R0 | Retrieval eval: replay only, no LLM | 0 | First |
| R1 | Generic subject path and loud failure | 0 | High |
| R2 | Entity resolution in the retriever (design in quality 3.3) | 0 | High |
| R3 | Message ranking: dedupe against the live window, blended recency, MMR | 0 | High |
| R4 | Lexical (BM25) fusion and optional cross-encoder rerank | 0 (small local model) | Medium |
| R5 | Entity-card embeddings as extra graph seeds | 0 (embedder only) | Medium |
| R6 | Relevance feedback from injected items | 0 | Low to medium |
| R7 | Budgeted assembly with provenance | 0 | High |
| R8 | One shared scorer | 0 | Medium |
| R9 | Intent-aware routing for broad recap queries | 0 | Low |

## 2. Current pipeline (as read)

1. **Seeds.** Scene characters and elements from `current_scene`, plus names matched in recent text (`_extract_character_names`, `_extract_element_names`, regex).
2. **Graph.** `entity_graph` unified aggregation with decayed traversal (`DecayConfig`) and convergence, producing `unified_*` scores.
3. **Per-subject selection** in `retrieve_context`: characters, groups, elements (scene elements plus graph-scored extras, capped at `_MAX_CONTEXT_ELEMENTS = 25`), events (`_select_relevant_events` plus graph picks), arcs, chapters, then a `_recent_state` annotation.
4. **Messages.** `_build_retrieval_anchors`, then `_fanout_query_messages(n_results=5)`, then `query_similar` (30 candidates, `all-mpnet-base-v2`), then a recency-band re-rank, then a per-message dedupe that prefers summary nodes.
5. **Render.** `context_engine` walks `_context_order` from `format_templates.json`. Each section reads `getattr(retrieval_context, attr, None)` and is skipped when the value is `None`.

Not reviewed: the internals of `_unified_entity_aggregation`, event selection, and the rendering budget.

## 3. Principles

- **No LLM calls on the read path by default.** An LLM-navigated lookup (TunnelVision) can be an optional mode later.
- **Deterministic and replayable.** The same transcript and state give the same context. R0 depends on this.
- **Budget is a parameter.** The 40k standing rule (`soak_optimization_plan.md` §35) is enforced in one place, not in every template.
- **Every injected item can say why it is there.**
- **Weights live in config and are tuned against R0.** No unexplained constants in code.
- **Keep fixes that were measured.** The recency band exists because pure similarity re-served a stale beat (the pact-hall beat stayed a top hit at consecutive checkpoints). Any ranking change must keep that case passing.
- **Precedents are hypotheses.** OpenVault, the closest published design for hybrid scoring and age buckets, was archived by its own author after poor results in long roleplays (`memory_comparisons.md`, section 5). Treat borrowed designs as ideas to test with R0, not as proven.
- **Degrade, never fail.** Optional components (reranker, embedder) fall back to the simpler path and report once.

## 4. Items

### R0 Retrieval eval — BUILT; the verdict is writer-side, not retrieval

Problem: the RAG path has never been properly exercised (`soak_optimization_plan.md` §20.3), and end-to-end judge scores mix writer quality with retrieval quality, so there is no way to tell whether a retrieval change helped.

Design: replay a recorded transcript with its per-turn state through `retrieve_context` only. Gold lists come from the planted notes the soak spreadsheets already carry (who knows a secret, a promise due at a scene, a technique learned at a turn, a rule stated once; see `quality_enhancements.md` section 9). A synthetic multi-scene history, as proposed in §20.3, works too. Metrics per checkpoint:

| Metric | Meaning |
|--------|---------|
| Recall | Share of gold facts present in the rendered context |
| Tokens per gold hit | Precision per injected token |
| Live-window duplication | Share of RAG-selected messages already in `last_x_messages` or the rolling summaries |
| False-seed rate | Entities seeded by name matching that no gold mention supports |
| Stale re-serve | A chunk served at consecutive checkpoints with no new mention of its entities |
| Knowledge render | Correct per-character stances (`quality_enhancements.md` 4.2) |
| Cost | Retrieval wall time and rendered tokens |

Cost: no LLM calls, so a run takes minutes. Exit criterion: baseline numbers recorded before R1 to R8 land.

**Built** (`e17102b3`, `benchmarks/retrieval_eval.py`). Recall is a **triad split** — rendered context vs state vs story prose — so the three failure classes separate: a retrieval gap (in state, not in context), a write gap (in prose, not in state), and writer non-echo (in both state and context, never in a reply). Of the seven designed metrics, the triad, knowledge render and cost are implemented; live-window duplication, false-seed rate and stale re-serve are not (they need the retrieval call traced, not replayed) and gate nothing yet. The needle matcher is still literal here, so the echo number it reports is a lower bound; term-family paraphrase tolerance shipped only in `writer_replay.py`.

**Verdict (s618, 53 turns):** every needle the writer echoed was in both state and context — zero write gaps, zero retrieval-only gaps, by-type retention 1.00. **The bottleneck is writer-side echo: 2 of 26 established notes ever appear in a reply**, and what is echoed is carried at low specificity. Baselines: `benchmarks/docs/r0_s618.md` (and s615/s616). Two scorer corrections landed with the tool: unicode normalization, and the established-needle denominator — 62 of 88 notes plant after turn 52, so the raw count understated recall.

### R1 Generic subject path and loud failure

Problem: `retrieve_context` has bespoke blocks for characters, groups, elements, events, arcs and chapters. A schema subject without one gets no `RetrievalContext` field, and `context_engine` skips it silently. That is how the Knowledge gap went unnoticed, and it conflicts with `quality_enhancements.md` section 2 ("no hardcoded subject structures").

Fix:

- **Default selector** for any `_context_order` subject without a bespoke one: graph-scored entries intersected with scene relevance, capped by a per-subject cap read from the schema, rendered with the subject's format template.
- **Generic storage.** Keep results in a `subjects: dict[str, dict]` map on `RetrievalContext`, and make the `getattr` lookup fall back to it.
- **Loud failure.** A one-time warning when a `_context_order` type resolves to `None`, and a hermetic test that every `_context_order` type in the example `format_templates.json` yields a non-`None` value for a populated fixture.
- **Per-subject injection policy.** A schema-level flag, `context: always | retrieved` (Luker's `alwaysInject`), so small stable subjects such as rules are injected every turn and leave the retrieval pool, while large subjects are retrieved. Luker also buckets recall candidates by type, because a shared top-K fills with the most numerous type (events) and starves the rest. The per-subject caps here already avoid that; keep them as floors in R7.

### R2 Entity resolution in the retriever

Design and evidence: `quality_enhancements.md` 3.3. Retriever-side work:

- Replace `_create_character_patterns`, `_create_element_patterns` and the unescaped `re.search(name, ...)` calls with the shared resolver.
- Use match tiers as seed weights in the graph aggregation.
- Do not seed on an ambiguous partial token.
- Test cases: `The Vault`, `Ray` against `array`, `Kit` against `kitchen`, a name with parentheses, two characters sharing a surname.

### R3 Message ranking

Current behavior (`query_messages`, `_fanout_query_messages`): 30 candidates (`max(n_results * 6, 30)`), sorted by `(band, -message_idx, summary_pref, similarity_position)`, where band 0 is within `_RAG_RECENCY_MESSAGES` (15) of the newest message. Consequences:

- Within a band the order is newest-first. Similarity only breaks ties between nodes of the same message. The docstring says the raw similarity order is kept within a band, and it is not.
- Any candidate in the last 15 messages outranks every older one regardless of score. With 5 results, an older and highly relevant message appears only if fewer than 5 recent candidates exist.
- Recent messages are probably already in the prompt (`last_x_messages`, rolling summaries), so the recent band may mostly return duplicates. Measure this with R0 before changing anything.

Changes, each gated by R0:

1. **Dedupe against the live window.** Drop candidates already present in the injected window before ranking.
2. **Blended recency.** Replace hard banding with an additive score: `distance + w_recency * age`, with `age` normalized from 0 (newest) to 1 (oldest) within the candidate set. Talemate's default `w_recency` is 0.1.
3. **MMR.** Skip a candidate whose cosine similarity to an already selected one exceeds a threshold. Talemate's default is 0.92.
4. **Recently-served penalty.** A chunk injected in the last N turns needs a higher score to be served again. This targets the pact-hall case directly, and it is what allows the hard band to go.
5. Keep the summary-node preference and the per-message dedupe.
6. **Score floor.** Weak matches are omitted instead of padding the result to 5.
7. **Age buckets instead of a blend (alternative to 2).** OpenVault splits candidates into old, mid and recent buckets, guarantees each a minimum share (20%, per its docs) and fills the rest by score. It attacks the same problem (old memories never surfacing) with less tuning than a recency weight. Choose between 2 and 7 with R0.
8. **Two-pass scoring.** OpenVault scores everything cheaply (lexical plus decay) and computes embedding similarity only for the top ~200. Worth it if the chunk pool grows large.

Fix the docstring whichever way the code goes.

### R4 Lexical fusion and optional rerank

- **BM25 over message chunks,** fused with the vector ranking by reciprocal rank fusion (k = 60). It targets proper nouns, code names and item names, where a 2021-era sentence embedder is weakest. SQLite FTS5 avoids a new dependency; check that the bundled SQLite supports it.
- **Optional cross-encoder rerank** of the top 30 candidates, keeping 5. Talemate ships this opt-in with `cross-encoder/ms-marco-MiniLM-L-6-v2` and falls back to the unranked list if the model fails to load. `scripts/cross_encoder.py` already exists in this repo; check what it found. Run it on CPU so it does not take VRAM from the LLM server.
- **Do not swap the embedder** (`all-mpnet-base-v2`) without an R0 comparison. A better benchmark score elsewhere does not imply better recall on these stories.
- **Precedents for the lexical pass.** OpenVault blends BM25 and cosine similarity with a tunable alpha and boosts exact-phrase and entity tokens. Graphiti runs BM25, cosine and graph expansion together and picks a reranker per search recipe (reciprocal rank fusion, MMR, cross-encoder, node distance).

### R5 Entity-card embeddings as seeds

Entities that matter but are never named ("the heist plan" for `Vault Blueprint`) are invisible to name matching. Embed `name + one-line summary` for each entry (characters, elements, groups, events), keyed by a hash of the text so only changed entries re-embed. At retrieval, the nearest cards to the anchors become extra seeds with weight `similarity * 0.5`, and the graph traversal expands them as usual. Vector seeds into graph expansion is the usual GraphRAG shape. Verify with R0 gold items that use unnamed references. Store the embedding model id with the vectors and rebuild when it changes: OpenVault validates a model fingerprint on load and re-embeds on a mismatch, which prevents silently mixing vector spaces after a model swap.

### R6 Relevance feedback

Track whether each injected item was used in the writer's reply: a name or alias hit, or embedding similarity above a threshold. Keep a small counter in a private field (like `_history`). Use it to demote items that were injected many times and never used, and as offline data for tuning weights. TunnelVision keeps a per-entry feedback map and Smart-Memory keeps `retrieval_count`.

Caution: "not mentioned" is not "not useful", because continuity facts work silently. So this is a demotion hint with a floor, and items above an importance threshold are exempt. The direction is not settled: OpenVault does the opposite and slows the decay of memories that keep getting retrieved. Let R0 decide which helps.

### R7 Budgeted assembly with provenance

Replace the single large `RetrievalContext` handoff with a list of blocks:

```
ContextBlock:
  subject, key, text
  tokens
  score
  reason      # seed:name | alias | hop 2 via X | rag:0.71 | scene cast
```

One allocator enforces the budget per purpose (writer context, DSS call) and drops the lowest-scoring blocks first, above each subject's floor. This puts the 40k rule in one place. Provenance also feeds the UI's "why was this retrieved" view (`headless_engine_ui_plan.md` P2). Keep `RetrievalContext` as a view built from the blocks so existing templates keep working.

Scoping the context that DSS update calls receive is the same allocator with a different purpose. See `soak_optimization_plan.md` §36.

### R8 Shared scorer

Knowledge selection (`quality_enhancements.md` 4.2), thread ranking (7.2), rule scoping (4.1) and message ranking all need a score built from importance, recency or staleness, graph proximity and similarity. Build one scorer module with weights in config instead of an ad-hoc function per consumer. Smart-Memory's `hybridScore` is the cautionary example: linear weights with hand-set constants (100, 60, 30, 80, 40, 50) and no eval behind them. Here every weight is tuned against R0 and recorded in config with the run that justified it.

### R10 Multi-hop retrospective scan (alternative to minting presences)

Framing correction: R10 is not a complement to minting unknown presences — it is the *reason not to mint them*. Policy A mints every unknown presence as a character entry; s605 measured its cost: of 14 post-cast characters, 10 were unnamed presences, crowds, or descriptive clauses, and one presence was minted twice under synonym names ("a silhouette" / "the silhouette") that no name roster can dedup. Policy B mints nothing ambiguous and relies on message-level retrieval to recover the presence if it ever becomes relevant ("I was watching in the shadows during the Ember Trials" -> the early scenes where the watcher appeared). Un-minted detail is then only as durable as the message index.

What already exists (measured on s605, run shounen_adventure__d6ae1808):
- Full-history coverage: 102 chunks, one per message, all the way back, embedded with all-mpnet-base-v2.
- The anchor inputs: scenes carry correct `start._message_node` / `end._message_node` (e.g. 100_1_1, 106_1_1).

Both prerequisites shipped (commits 88dd9d71, 0c43bda9) and validated on s606 (27 turns, 0 tracebacks):
1. Verbatim chunks now exist. `save_message_chunks()` is wired into `summarize_latest_state` — every driver stores sentence/quote-level chunks, not just the production entry (which never called it in the soak: zero `Stored ... message chunks` lines in any pre-fix log). Measured cost: speaker determination, 55 of 315 calls and 169s of 3209s (5.3%) on the first segment. Raw-chunk deletion is scoped to non-summary nodes, because summaries share the message_idx with raw chunks and the old delete-first erased the output message's summary every turn in production.
2. Scene ids stamp onto raw chunks. The backfill now resolves entry identity from the dict key or `title` (the code read a `name` field these entries do not have, and looked for an `events.events` container no subject writes), so chunks carry scene_id — verified on live data: 5 raw chunks stamped `The Breach at the Iron-Bound Gate`.

Scene ranges are real (commit 4edeef76). The archive path had stamped `start._message_node` with the *current* message node — the unit's end — so every range was one message and the anchor hop scanned almost nothing; the LLM was never the cause. `start` is now the previous unit's `end` + 1 (first unit falls back to the scene's start tracker, then message 1). Validated on s607: spans went 1 -> 4-6 messages, chained with no gaps, 20 raw chunks stamped per scene instead of 1-2. Commit 885b3175 additionally disambiguates a reused archive title, which had been silently overwriting the earlier entry and orphaning its messages from every range (7 archivals -> 6 entries in s607).

SHIPPED (commits in the feat(rag)/fix(rag) series, validated s614/s615/s616). The mechanism lives in `_r10_anchor_seeds` (context_retriever.py): a query phrase-matches archival units (2-3 token phrases with >= 2 content words over name/title/formal_name/aliases, containers discovered from the loaded events/arcs data), requires >= 2 units that ended before the current scene began, reads the verbatim chunks inside their unioned message ranges, and recovers entity names into the graph aggregation's seed set. Hermetic: `scripts/selftest_r10.py` (12 checks over the real s610 snapshot + a temp seed-dir tree).

Measured, not assumed: the gate opens on essentially every turn (the query is the whole accumulated context, which quotes the story prose), at a median ~5-6s per firing — ~1.8% of wall time. An A/B against the >= 2-unit gate without the age filter (seed 615, both arms in one run) showed no firing-frequency and no quality difference, so the age filter was kept for correctness, not savings. Quality impact is currently neutral: notes/style/quality moved within run variance, because the retention failure it was meant to address is write-side (entity minting and description rewrites), not read-side recall.

Two non-obvious implementation facts: (1) the in-memory index is empty at retrieval time and each persisted session index is rebuilt from that turn's own message window, so the scan unions the in-memory index with every sibling session's persisted docstore; (2) legacy `Text` fields were `list[str]` and are now `str` (129a5401), which the render path already tolerated and the validator now enforces.

Policy A vs B is settled in practice: the minting gate shipped (`e2bc4d0c`) — stable designation required at mint time, aggregates excluded as the first rule, article-variant dedupe deterministic — and s623/s624 measured post-cast junk fall from 10/14 (s605) to 2/4, the residue being partial-name duplicates ("Master Orrel Vance" + "Master Vance") that only `reidentify` (`quality_enhancements.md` 3.5) closes. R10 stays the reach-back path for generic aliases, not the reason to stop minting.

### R11 Speaker attribution as a typed decision (replace the speakers_llm call)

**Current shape and cost** (`message_chunker._determine_speakers`, measured s606): three stages per paragraph — `Name:` regex prefilter, LLM call (`speakers_llm`), spaCy fallback. The LLM stage returns a free-form JSON array of names that is *unioned* with the regex set, so it can introduce phantom names, no stage validates against the cast, and the prompt carries no candidate list at all. 55 of 315 LLM calls and 169s of 3209s (5.3%) in one segment, one call per paragraph.

**Shape of the refactor:** speaker attribution is a closed decision — the answer is always a member of the current scene's cast plus pseudo-speakers (user, narration). That is exactly the decision-model shape: state (paragraph + candidate pool + one-line descriptor per candidate) and typed Choice questions in, a calibrated probability per option out, nothing generated and nothing to parse. Candidates:
- **Jev** (TypeSafe AI decision / "System One" model; Cloudflare Workers AI's Clef family is the same shape). Batching is the point — six questions cost about one call.
- **Open-weight smalls** (e.g. femto-jev, ~7.7M params) run locally on CPU beside the LLM server, so they add no GPU contention; the decision model is tiny.
- **Interim, no new dependency:** keep the local LLM but constrain it — send the cast list, demand one name per quoted segment, and validate parsed names against the pool with one retry on violation. Most of the type-safety win today, and it adds the pool validation the current path lacks.

**Is the current embedding model fit for this?** all-mpnet-base-v2 measures semantic similarity, and speaker identity is not content similarity — everyone in a scene talks about the same thing and a quoted segment is short. It is not fit as the decision mechanism. It *is* fit for the complementary signals: segment vs. each candidate's recent dialogue as a style-match tie-breaker when the decision distribution is flat, and quoted-vs-narration segmentation. Recorded here so the question stays settled.

**Mechanism:** per paragraph, split into quoted segments; one Choice question per segment with options = the cast; merge results; fall back to the existing regex/spaCy path only when the pool is empty or every option sits under a confidence floor. Options are canonical names, so alias handling is explicit (R2's resolution feeds this directly), phantom names become structurally impossible, and per-decision latency is constant. Speaker metadata composes with R3/R10 since it rides on chunk `scene_id` stamping.

**Verification:** hand-label a small golden set (30-50 quoted segments across 3 runs, cast known from those runs' state snapshots), then compare paths on precision/recall/name-exactness plus calls eliminated and p50 latency.

**Open:** (1) runtime — local small decision model vs API through the router (`:5007`); (2) whether user and narration need explicit pseudo-speaker options in the pool; (3) the confidence-floor value below which the fallback path runs.

### R9 Intent-aware routing (low priority)

OpenVault classifies a query as broad ("what has happened so far") or local (a scene question) and, for broad ones, injects the global world summary instead of scene-level memories. DSS has the pieces: the canon synopsis (`canon_synopsis_p0.md`) and the archives. A cheap rule with no LLM call could route recap-style user messages to the synopsis block. Do it only if R0 shows recap questions failing.

## 5. Rollout

0. R0 baselines.
1. R1. Small, and it prevents the next silent drop.
2. R2, together with the Resolution probe (`quality_enhancements.md` section 9).
3. R3 steps 1 and 4 first (dedupe, recently-served), measured. Then steps 2 and 3.
4. R7. It also unlocks `soak_optimization_plan.md` §36.
5. R4 and R5, only if R0 shows the gap they target.
6. R6 and R8, then R9 if R0 shows recap failures.
7. R11 independence: it removes calls rather than adding retrieval, so it can land any time; alias-resolved option names arrive with R2.

## 6. Not planned

- **LLM-navigated retrieval** (TunnelVision's tree walk). It costs a call per turn, and DSS already averages about 30 calls per turn. Revisit only as an opt-in mode for explicit recall questions.
- **Presence-derived knowledge** (Talemate). It needs presence metadata on every message and heavy invalidation machinery. The schema-driven edges in `quality_enhancements.md` 4.2 are the chosen design.
- **Swapping the vector store.**

## 7. Open questions

- How much of the RAG-selected messages duplicates the live window (R3 step 1)?
- `_safe_subject` silently drops a whole subject when a name raises `re.error`. Should it warn visibly (`quality_enhancements.md` 3.3)?
- What did `scripts/cross_encoder.py` find, and was it ever run on a long-horizon history?
- Once seeds are cleaner (R2), do the `DecayConfig` weights need retuning? They may be compensating for noisy seeds today.
- Where do the `_unified_entity_aggregation` thresholds come from, and are they tuned per story type?
