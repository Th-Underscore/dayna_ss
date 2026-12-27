# DSS Quality Plan

Scope: state quality for LLM roleplay (current goal), general enough for other memory-system uses later.
Evidence: the `scifi_heist` seed-524 soak (100 turns, `compressed` cadence) and the v0.2.0 source. Performance work is tracked separately (`soak_optimization_plan.md`). Related plans: read-side ranking in `retrieval_plan.md`, the engine and UI boundary in `headless_engine_ui_plan.md`, and how DSS compares with Smart-Memory, TunnelVision and Talemate in `memory_comparisons.md`.
Section numbers are final; older item numbers from the flat pre-split TODO are not tracked here.

## 1. Summary

| Section | Item | Extra LLM cost | Priority |
|---------|------|----------------|----------|
| 5.1 | ~~`description` split (stable vs. current status)~~ **DONE** `4efa3063` | Negative (fewer tokens) | ✅ |
| 3.1 | ~~Change history (per-field diffs)~~ **DONE** `78dd784b` | 0 | ✅ |
| 3.2 | Shared `source` convention and precedence rule (with a `user` rung) | ~1 token per item | Medium |
| 3.3 | Entity resolution shared by write and read paths | 0 | High |
| 3.5 | Renaming, splitting and merging entities (`reidentify` + `split_from`) | 1 gate question per rename/merge, 0 per split | High (rename/merge), Medium (split) |
| 3.6 | ~~Entity minting: shared names-only enumeration → deterministic routing~~ **GATE MEASURED — build NOT justified** (Dec 11, `mint_classify.py`, 9 runs offline: junk share 0–44%, spread within one config family; classifier is shape-only so it over-counts) | One names-only call per scene boundary | ⛔ classification half closed; duplication half still unmeasured |
| 3.7 | Entity identity at the source — placeholders in scene cast vs post-hoc near-duplicate description scan vs `same_as` pointer | Flat list declaration, 0 LLM calls for the scan | **Open** — settle with the offline scan probe, not by design choice |
| 3.4 | Rewind safety for swipes, edits and deletes | 0 | High |
| 4.1 | ~~World rules as deviations from real life~~ **DONE** | 1 call per scene boundary (rules query only) | ✅ |
| 4.2 | ~~Epistemics (who knows what)~~ **DONE** — `Knowledge` subject + `KnowledgeItem` dataclass + `on_new_scene` trigger + format template; writer-side rendering fixed; per-character stance lines (`knows`) now render in the character block, 12/16 populated (s610) | 1 call per scene | ✅ |
| 4.3 | ~~Plans (KnowledgeItem `type: plan`)~~ **DONE** | Rides on existing knowledge calls | ✅ |
| 4.4 | `plans` map restructure (draft) — `held_by`/`known_by` split, ordered `steps`, one-directional event tie | Rides on existing knowledge calls | Medium |
| 4.5 | Path-bound knowledge items (far item — blocked behind 3.5's routing machinery + the minting gate) | Rides on existing knowledge calls | Far |
| 4.6 | In-world lexicon — a shared `TermDef` gloss on Element/Group/Character/WorldRule, rendered inline and as an aggregated glossary | ~1–2 tokens per entry, no new call | Medium — after the replay probe |
| 5.2 | ~~Values for characters~~ **DONE** — 16/16 characters populated, `source: inferred` dominant (s610) | Set at creation, revised on milestone | ✅ |
| 5.3 | ~~Goals / intent~~ **DONE** — 16/16 populated with sensible horizons (s610) | Folded into the scene-boundary call | ✅ |
| 5.4 | Spatial and physical state — `last_seen` **IMPLEMENTED** (two derived axes + `present`), unvalidated live | Zero LLM calls, derived at retrieval | Medium — **5.6 is unblocked** |
| 5.5 | Ownership and possession — `owned_by`/`held_by` on Element (title vs custody) | Rides on `add_new`/`branch_update` | High |
| 5.6 | Conditions (status effects) — one `conditions` map with a valence enum | Rides on `add_new`/`branch_update` (unconfirmed) | Medium — after `last_seen` |
| 6 | Skills, aptitudes and anchored scales | Small, plus a short `can_do` per entry | ✅ schema rework done (attributes/skills as keyed dicts) |
| 7.1 | Event provenance and milestone types | ~1–3 tokens per item | High (provenance), Medium (types) |
| 7.2 | Threads | 0–1 call per scene | High |

Relationship asymmetry is already handled. Bidirectionality exists for entity-graph retrieval, not for the relationship data itself, so there is nothing to add.

## 2. Principles

Every addition should respect what the timing data showed, otherwise quality is paid for in minutes per turn.

- **No new per-entry LLM calls.** Entry-level patch calls were ~57% of DSS time. Ride on existing calls or on one batched call per scene boundary (`on_new_scene`).
- **Prefer code-derived over LLM-derived.** If a value can be computed from `current_scene`, event participants or the applied-update log, compute it.
- **No hardcoded subject structures in code.** Deterministic logic must be self-contained and convention-driven (e.g. "any `TimePoint` field named `end` syncs from `current_scene.now.when`"), not per-subject field-name lists. The `scene_archive_template` pattern (Jinja2 template in schema defaults) is the model: the "which fields, from where" knowledge lives in the schema, the code renders generically. A small rule table (name pattern + type → action) is acceptable; a hardcoded list of `StoryEvents.end.when = ...` is not.
- **Keyed, bounded, patch-style fields.** The path/value patch format works, with `NO_UPDATES_REQUIRED` as the cheap exit. Index-addressed lists flip-flop (3.2), so key new collections by name or slug and cap anything log-like.
- **One source of truth per concept.** Derive views instead of generating the same fact twice.
- **Add a field only where something consumes it:** writer context, code validation, capping or a probe. This applies to `source` (3.2) and to scales (6.2).
- **Coerce enums in code and never retry.** Retries were 7.6% of DSS time. Map unknown values to the nearest valid one or a default.
- **Define each taxonomy once, in the system context,** the way the universal Importance Scale is. An enum's real cost is the placeholder text and example JSON it adds to every prompt, which currently sits in the uncached part. Keep per-field placeholders to one line.

## 3. Foundations

### 3.1 Change history

Goal: a git-diff-style record per field, so the system can answer "what changed, and when" without rescanning scenes.

The update-apply path already computes `old_value` for every validated update (the soak log prints `Applying update: <path> == <old value>`). Persist it:

```
_history: list of { turn, scene, path, old, new, reason? }
```

- Store it in a private field (leading underscore) that the traversal skips. There is no per-turn prompt cost and no extra LLM call. `reason` stays empty unless the model supplied one.
- Retrieve on demand (for example via `dss_get_info`), not by default. Filter at read time: skip `importance`-only and time-bump (`end.*`) changes.
- Compact when a field's history exceeds a cap (start at 20), collapsing old entries into one line per scene.
- It makes other items enforceable: a field that changes every scene becomes visible (5.1), and it supplies the tier-increase rate (6.2).

Follow-up (not yet implemented): add `node` (the message node of the turn that produced the patch) and `actor` (`llm` | `user` | `system`) to each entry. Both are free at write time. `node` is what makes rewind possible (3.4) and `actor` is what makes user-edit precedence enforceable (3.2). A read of state as of an earlier turn is already possible in principle by loading that turn's snapshot directory (3.4 Evidence); `node` adds a turn-to-directory index and a cheaper replay of `_history`. Graphiti's bi-temporal edges are the reference (`memory_comparisons.md`, criterion 17).

**Planned: `get_data(message_id)`** (on top of the committed jsonpatch delta history, `utils/history_delta.py`'s `state_after`): `get_data(30)` returns the data as of message 30, letting us read state *during* a scene rather than only at turn boundaries. Robustness note: data is summarized *after* an assistant message, so a user-message index must resolve to the correct boundary (the state as of the last completed assistant turn at/below that index), not crash or return the wrong side.

### 3.2 Source and precedence

`source` records how a fact is known. It earns its place only where something consumes it:

1. **Writer context:** hedge or omit `inferred` items.
2. **Precedence, enforced in code:** a weaker source cannot overwrite a stronger one. Upgrades are allowed. Conflicts go to the change log.
3. **Capping:** drop `inferred` items first.
4. **Probes:** check that inferred items are not asserted as canon.

Vocabulary: one base enum with refinements. Precedence is `user` > `observed` > `told` > `inferred`.

`user` is never emitted by the model. Code stamps it on any edit made through the UI, or through an LLM-assisted edit the user approved (`headless_engine_ui_plan.md` P5). A path stamped `user` is locked against LLM patches until the user unlocks it, and the attempted overwrite goes to the change log. It costs no tokens and it is what makes direct editing safe. Precedent: TunnelVision never lets background automation rewrite authored (`constant`) lorebook entries (`memory_comparisons.md`, criterion 7).

| Base | Refinements | Used by |
|------|-------------|---------|
| `observed` | `witnessed`, `stated`, `demonstrated` | Knowledge (`witnessed`); values, goals and skills (`stated`, `demonstrated`) |
| `told` | `overheard` | Knowledge |
| `inferred` | none | Everywhere |

Values, goals and skills keep `stated / demonstrated / inferred`, because self-professed versus shown through action matters for them.

Where to apply it:

| Subject / field | Decision | Notes |
|-----------------|----------|-------|
| Knowledge (4.2), values (5.2), goals (5.3), skills and aptitudes (6.1), threads (7.2), rules (4.1) | Yes | An inferred thread cannot create an obligation |
| Relationships on characters and groups | Trial | Measure the revisit rate before and after |
| Event `origin` (7.1) | Already covered | `reported` is the event-level analog of `told` |
| `traits`, `quirks`, `preferences`, `fears` (`list[str]`) | No | Structuring plain string lists costs more than it returns. Use the change log |
| Hidden element properties | Route elsewhere | Use `knowledge` with `known_by` |
| A character's self-told backstory | Route elsewhere | Use `knowledge` with `status`; do not assert it as true |

Evidence for the relationship decision: per-path churn in the soak's applied updates. "Revisited" means a later patch's old value equals an earlier one, so the field returned to a previous state.

| Subject | Field | Paths | Updates | Updated 2+ times | Revisited |
|---------|-------|-------|---------|------------------|-----------|
| elements | relationships | 134 | 260 | 51 | 30 |
| elements | description | 76 | 193 | 36 | 19 |
| groups | resources | 42 | 111 | 23 | 18 |
| groups | aliases | 22 | 94 | 20 | 12 |
| characters | relationships | 14 | 34 | 3 | 1 |

- **Index-addressed lists inflate the table.** `resources`, `aliases` and `description` are addressed by position (`resources.2`), and positions shift. Use keyed or deduplicated lists there, not `source`.
- **Element relationships are the cleaner signal.** They are dict-keyed, and 22% (30 of 134) revisited an earlier value.
- **The churn is in the lowest-value place.** Element relationships link props and locations. Consider restricting them to important elements, or dropping them, before adding `source` there. Characters and groups have too few relationship updates to judge yet.

### 3.3 Entity resolution (write and read paths)

Goal: one definition of "which entity does this string refer to", used wherever the engine turns text into a key.

Evidence (static read of `a3c64b4`):

- **The write side is already good.** `agents/data_summarizer/parsing.py` has `_normalize_entry_name` (alphanumerics only), `_resolve_dict_key` (exact, then normalized, then alias match) and `_retarget_dict_key` (re-addresses a lookalike key such as `The_Second_Runner` onto the canonical `Second Runner`). `_collect_entry_aliases` walks any nested `aliases` array, schema-agnostic.
- **The read side is separate and weaker.** `rag/structured_rag/context_retriever.py` does its own matching:
  - `_create_character_patterns` and `_create_element_patterns` compile `(full|first|last)` case-insensitive regexes with no word boundary and no stopword filter. A multi-word name that starts with an article ("The Vault") adds `The` as a standalone alternative, which matches almost any sentence. A short name matches inside other words (`Ray` in `array`, `Kit` in `kitchen`).
  - `_get_relevant_elements` and `_get_relevant_groups` call `re.search(name, context)` with the name **unescaped**. A name containing `(`, `+`, `.` or `?` is read as a pattern, so it can raise `re.error` or match the wrong text. `_safe_subject` catches the error, prints a traceback and substitutes an empty subject, so the whole elements or groups section silently disappears from that turn's context.
  - Aliases are consumed on the read side only for groups. Characters and elements have no top-level `aliases` field, so a nickname or title never resolves to them.
- **Why it matters.** Matches become `initial_entities`, which seed the graph traversal. A false positive pulls unrelated state in through decay and inflates context against the 40k standing rule (`soak_optimization_plan.md` §35). A false negative loses the seed.
- The "Entity references" problem in section 10 (the model paraphrasing a slug) is the same problem on the write side.

Design:

- **One resolver module** used by the retriever, `data_summarizer` and the section 10 validator. Reuse the `parsing.py` functions; do not write a second implementation.
- **Index per subject:** normalized name to key, normalized alias to key, partial token to a list of keys. Build it on load and update it when an entry changes. Per section 2, no per-subject field-name lists: aliases come from any `aliases` list `_collect_entry_aliases` finds, and a schema may also declare an `aliases` field on characters and elements.
- **Matching rules:** `re.escape` everywhere. Word boundaries (`(?<!\w)` and `(?!\w)`). Strip a leading article before deriving partial tokens. Ignore partial tokens under 3 characters or in a small stopword list. A partial token that maps to more than one entity is ambiguous and does not seed on its own.
- **Match tiers set the seed weight** in the graph traversal: full name 1.0, alias 0.9, unique partial 0.5. These are starting values, to be tuned with the Retrieval probe in section 9.
- **Aliases cost almost nothing to create:** ask for them in the character and element `add_new` output (a few tokens). Keep them as a deduplicated, append-only, capped set (start at 8), not an index-addressed list, to avoid the churn shown in the 3.2 table.

Additions from reading Graphiti and OpenVault (`memory_comparisons.md`, criterion 3):

- **Stages, cheapest first.** Exact normalized name, then alias, then a fuzzy match, and only then (optionally) an LLM. Graphiti's deterministic stage compares character-shingle sets (Jaccard at least 0.9) and has an entropy guard: short or low-information names are not fuzzy-matched, because they collide, and move on to the next stage. Use the same guard here.
- **Merges leave redirects.** When two entries are merged or a key is retargeted, keep an old-key to canonical-key map (OpenVault's `_mergeRedirects`, followed through chains with a cycle guard), so a later paraphrase of the old name resolves immediately. This persists what `_retarget_dict_key` decides per call today.
- **Type-aware thresholds.** Per its data-schema doc, OpenVault merges people on high embedding similarity but requires token overlap for other entity types. Characters and elements here likely need different rules.
- **Identity fields.** Graphiti lets a type declare identity properties that match before any fuzzy step. A schema could declare `identity: [...]` per subject (default: the name), which keeps the resolver schema-driven.

Cost: 0 LLM calls. Retriever-side details are in `retrieval_plan.md` R2. Verify with the Resolution and Retrieval probes (9).

### 3.4 Rewind safety

Problem: swipes, regenerations, edits and deletes happen every session. DSS applies patches after each turn. Regenerating or swiping the latest reply is already safe, but editing or deleting an earlier message loses state (see Evidence).

Evidence (read in the code at `a3c64b4`, not run): state is stored in one directory per turn, keyed by a hash of the full history (`retrieve_history_path` in `context_engine.py`). Each turn loads the previous turn's directory and writes a new one, so these are content-addressed snapshots, and the message index lives inside each one. A swipe or regeneration restarts from the same pre-exchange directory, so the latest turn rewinds correctly by construction. Discarded branches leave orphaned directories behind. An edit or deletion earlier in the chat changes every later hash, no matching directory exists, and `prepare_context` creates an empty directory holding only the schema files, so state appears to be lost. `backtrack_history` in `core.py` is the hook meant for this, and it is currently a placeholder that does nothing. For comparison, TunnelVision snapshots each write and `revertInvalidSnapshots` undoes any whose message was swiped, edited or deleted, keyed on message identity so it needs no host event arguments. Smart-Memory subscribes to swipe and delete events.

First step (small): implement `backtrack_history` by nearest-prefix snapshot.

- Hash progressively shorter prefixes of the history (the same `hash_key` over `history[:k]`) and find the longest prefix whose directory exists.
- Copy that directory (state and message index) forward as the starting state.
- Replay the exchanges after the prefix through `summarize_latest_state`, at full cost, or accept the gap and mark the state stale until a replay is run (open question in section 10).
- Garbage-collect orphaned directories (swiped replies, abandoned branches) by age, keeping the last N branches.

Cost: 0 LLM calls to restore, plus N turns of DSS calls if the missing turns are replayed.

Finer-grained rewind, building on 3.1 (only if the first step is not enough):

- Every `_history` entry carries `node` and `actor`.
- `rewind(to_node)` applies the inverse of every `llm` entry with `node` greater than `to_node`, newest first. The `old` values are already stored. `user` entries are never reverted automatically; they are listed for the user instead (3.2).
- The 3.1 compaction cap can discard the old values rewind needs. Keep the last N turns (start at 10) uncompacted and compact only older entries.
- State that is not a field patch needs its own inverse: record creates as `{path, old: <absent>}`, keep the previous version of regenerated digests (`synopsis`), and refuse to rewind past a chapter or arc archival boundary at first.
- Detect a rewind by comparing the chat's message-node list with the last applied node, so no host event is required.
- The message-chunk index has the same problem: chunks for removed messages must be dropped. Check whether `message_chunker` already does this.

Alternatives found in other systems (`memory_comparisons.md`, criterion 8):

- **Commit log keyed by message (Luker).** State is the replay of every commit whose (message, swipe) still exists in the live chat, so edits, swipes and deletes need no event handler and no inverse patches. Luker's log once grew to about 19 MB for about 1 MB of data until commits became incremental, so store diffs, not snapshots. DSS's `_history` is already per-field diffs. The decision is whether it becomes the source of truth (`headless_engine_ui_plan.md` P1) or stays an audit trail with inverse patches applied on rewind.
- **Commit lag for slow subjects (OpenVault, Summaryception).** Both avoid rollback by processing only turns that have aged out of a recent window, so a swipe never reaches memory. That cannot work for `current_scene`, because the writer needs this turn's state, but it suits subjects that change slowly and are consumed later: chapters, arcs, `knowledge` and the canon synopsis. Apply those N turns late, and rewind only has to cover the fast subjects.
- **Provenance counting (Graphiti).** Each edge records its source episodes, and `remove_episode` deletes only what no other episode supports. It does not matter for tail rewinds, but it would if mid-chat edits are ever supported.

Cost: 0 LLM calls. Verify with the Rewind probe (9).

### 3.5 Renaming, splitting and merging entities

Observed failure (s615/s616, turn 48 rolling overview): "Hesper Lowe is stored as an applicant rather than the Examiner." The DSS cannot rename an entry, so a revealed identity leaves two entries for one person, and the judge correctly marks the contradiction. The entry key is the display name, `add_new` keys by whatever name the model emits, and nothing in the schema recursion expresses "this entry IS that entry."

The taxonomy, and why it is smaller than it first looks:

| Case | Shape | Mechanism |
|------|-------|-----------|
| Rename (one entity, new primary name) | key move | `reidentify` |
| Merge (two entries, one entity) | `reidentify` + delete the loser | `reidentify` |
| Split (one entry acting as two, revealed as two) | create + re-attribute | `add_new` + copy + `split_from` link; full re-attribution deferred |

**Rename and merge are the same primitive.** "These two entries are one entity, primary name X" covers both; merge just deletes the follower. Split is the only genuinely new shape, because it must re-attribute every *past* reference, which is a chain (decide once, update N archival units), not a single traversal visit.

**UUIDs: rejected.** The path-patch system has the model emit entry names in paths. A UUID cannot be emitted by a model that does not hold the name→UUID mapping, so every emitted path segment becomes a resolution step, and every mis-resolution silently creates a new key — the exact corruption class already fixed several times (spurious `.0` keys, flattened scene dicts, placeholder keys). Names-as-keys plus alias-rich entries plus a `reidentify` action gets the same durability without the resolution layer. Where names hurt (generic aliases causing retrieval noise), R10's retrospective scan is the reach-back path, and its cost is bounded by the relevance threshold.

`reidentify`, following the `check_archive` division of labour — the LLM decides identity, the engine owns keys and pointers:

- **Decision layer (the only LLM judgment):** a gate question at a scene boundary, or on `add_new` when a new entry's alias set intersects an existing entry's (the collision signal): "the applicant Hesper Lowe and the Examiner are the same person — YES, primary name = X?" The existing YES/NO gate pattern; no new agency, no tool calls.
- **Execution layer (all deterministic Python):**
  1. Rekey under the new primary name, reusing the archive title guard's numeric-disambiguation when the name is taken.
  2. Shift the old key into the alias field. Needs an `alias_field` convention declared per dataclass in schema `defaults` (Character/Element/Group already have `aliases`); that declaration is the only schema addition.
  3. Rewrite incoming pointers across all subjects. The entity graph's `get_schema_relationship_map` already knows which fields hold entity references, so the rewrite is a mechanical tree walk over that field list — no new structural knowledge.
  4. Keep the old name in the alias set. The retriever builds patterns from name+aliases automatically, so retrieval keeps matching; the generic-alias cost is measured during the smoke.
  5. `message_index`: metadata rewriting is the same mechanical walk as (3); the embedded text keeps the old name and still matches via aliases, so message edits are optional and deferrable.

**Split, minimal viable version:** `add_new` + copy the shared identity and aliases + a `split_from` link field, and let normal per-scene updates attribute future scenes. Past scenes keep the shared reference; that residual is what R10 papers over at reveal time (the reveal turn's context pulls the early shared-identity scenes). Full retrospective re-attribution (LLM judgment per affected archival unit) needs the plan/event-queue mechanism in `architecture_notes.md` and is deferred.

Sequencing: `alias_field` declaration → `reidentify` (rename + merge, mechanical, schema-declared trigger) → measure generic-alias retrieval cost in its smoke → split as add_new + copy + link. UUIDs: no.

**Shipped since:** the minting gate (`e2bc4d0c`) — stable designation required at mint time, aggregates
and descriptive clauses excluded as the first minting rule, article-variant dedupe (`a silhouette` ==
`the silhouette`) deterministic in the shared entry-name filter. Validated s623/s624: post-cast junk fell
from 10/14 (s605) to 2/4, and the residue is partial-name duplicates ("Master Orrel Vance" + "Master
Vance") — non-contiguous splits that no name-level determinism can close. That residue is the merge
case above arriving as a duplicate rather than a rename, which is the argument for `reidentify`.

### 3.6 Entity minting: classification and identity

Evidence:

- Four independent minting sites exist today — `CharacterMap`, `GroupMap`, `ElementMap`, `KnowledgeMap` — each firing its own `add_new_query` on `on_new_scene`, each in isolation, each inventing its own candidate list.
- The routing guidance is already written. `_build_subject_routing_guide` (`agents/data_summarizer/prompts.py`) prepends a schema-derived SUBJECT ROUTING block to every `new_entry_query_prompt_template`, derived from `subject_routing` and naming the exact conflations: *"never put a named person or a speaking/recurring being in elements — that belongs in characters"*, *"never put an organization, committee, or crowd in elements — that belongs in groups."* It rides on top of the minting gate (stable designation, descriptive-clause ban, aggregates excluded as the first rule), article-stripping dedupe, and cross-subject roster exposure.
- That guidance is **model-dependent**. Same prose, two models: 2 of 4 post-cast entries junk at 50 turns on s623/s624 (MeroMero) versus **48% (10 of 23)** on the 86-turn run — and that run used the `step-5-preview` guide, so the 48% is guide-confounded. The model currently running is MeroMero, the model the gate was validated on.
- **Cross-subject duplication is structural, not a prompting failure.** At the moment `CharacterMap` answers, `GroupMap`'s answer does not exist yet. No wording change can close that asymmetry; the information is simply not on screen.

The two failure classes need different mechanisms, and conflating them is why this keeps getting re-litigated:

| failure | measured example | shape |
|---|---|---|
| **Classification** — which subject | "Bran Gale" minted as a group; "the gate guards" minted in characters *and* groups | one correct answer per entity → arbitration |
| **Identity** — is this the same thing | "a silhouette" / "the silhouette"; "Master Vance" / "Master Orrel Vance"; a crowd under three variant names | string resolution → matching |

Guidelines address classification and are already implemented. They cannot address identity at any volume — that is the same conclusion `reidentify` (3.5) reached, and why partial-name dedupe is a deterministic-only residue.

Shape — three phases, one new enum action, all predicates schema-derived:

1. **One shared enumeration** at the scene boundary, **names only**, with SUBJECT ROUTING prepended. A flat list of short names. Batch *enumeration* is cheap and low-risk; batch *generation* is what caps and misses, so separating them is what defuses the recall objection to a single-pass design — one coherent view of the scene replaces four type-filtered views.
2. **Deterministic routing**, strongest evidence first, no LLM: exact or alias match to an existing entry in subject X (this alone routes "Bran Gale" to characters, since the name already exists there); scene-cast membership from `current_scene.now.who`; aggregate or plural form → groups; named and speaking → characters; otherwise the subject with the most referential support.
3. **The four minting sites stay exactly as they are**, but receive their routed candidates instead of inventing a list. Cross-subject duplication becomes structurally impossible — each candidate is minted once, by the one subject that owns it.

Identity is not re-addressed here: name dedupe plus `reidentify` remain the mechanism, and 3.5's alias work is its input.

Cost: one names-only call per scene boundary, replacing nothing and adding nothing to the four generation calls. Slightly negative in prompt terms — the four `add_new_query` calls become `new_entry_prompt_template` calls over a shorter candidate list.

**Validate before building.** The question is not whether the schema can express this but whether the current model still needs it. Re-run the s605/s623/s624 classification method on one current-model run: if MeroMero holds the line as it did at 50 turns, the 48% does not generalize and this is unjustified risk. The 86-turn run is also the run where the shared enumeration would have mattered most, so it is the right fixture either way.

**Gate measured (Dec 11, `benchmarks/mint_classify.py`, offline, nine runs):** junk share by shape-classification of the final character roster — `d489fbca` 0%, `864ad356` 0%, `b7c4cbc8` 0%, `67654f94` 12.5%, `9c690aae` 15.4%, `c5d336f7` 20%, `9f35ce03` 26.1%, `659683c2` 36.4%, and `5b38d9e8` 44.4%. So the answer is **model-dependent, exactly as suspected** — and it is not a single model swap but a per-run spread from 0% to 44% within the same configuration family, which is worse than the confound the doc warned about. The 86-turn run's 26.1% (not 48% — the by-hand count included duplicates and cross-subject entries this shape classifier does not) is in the middle of the pack, not an outlier.

Two honest limits on that number, both of which cut *against* building: (1) the classifier is shape-based and cannot separate a stable determiner-led designation from a junk one — "the Examiner" is legitimate, "the hooded figure" is not, and no word-count or determiner rule distinguishes them, which is precisely why the minting gate is a prompt rather than a validator. So 26.1% is an upper bound, and a loose one. (2) It measures only the junk half of the gate; cross-subject duplication needs the four rosters, which the offline snapshots do not carry. The classification half is answered **"build is not justified on evidence"; the duplication half remains unmeasured.**

The classification failure the gate was built for is still real at the top of the range (659683c2's 4 descriptive clauses, 9f35ce03's 5), so the gate stays; what is *not* justified is 3.6's shared enumeration and routing machinery, which would replace four working promotions with one for a defect whose measured size is inside the gate's existing error bar.

Open: does phase 1 need its own trigger action or can it ride `on_new_scene` as a pre-pass? Where a candidate matches entries in *two* subjects (the crowded scene in s605 matched three variant names across two subjects), phase 2 has no tie-break — first-match wins, or hold for the LLM. Should the enumeration also cover the event branches (`StoryEvents`, `OffscreenEvents`), which mint today and are the largest entry counts, or stay scoped to the four entity subjects for the first increment?

### 3.7 Entity identity at the source: alternatives to mint-time deduplication

Observed failure (s122, turn 031): `Old Ash` was minted at turn 027. The story then reveals him —
*"Master Orrel Vance," he says* — and `add_new` minted a second entry. `Old Ash` remains in state
**and** in the writer's context on every turn (17-44 mentions per turn throughout), so this is a
duplicate-identity defect, not a context-loss defect. Correction to an earlier note: the roster
never omitted him — at 20:23 the character `new_entry_query` was shown
`['Soren Hakari', 'Kira Hakari', 'the Examiner', 'Bran Gale', 'Mirelle', 'Old Ash']`, the prompt
already carried the DUPLICATES rule and `{{ branch_list }}`, and the model replied `["Orrel"]`
anyway. (The earlier "left the roster" claim came from sqlite filters in naive UTC reading s121's
calls; s122 runs 22:05-02:12 UTC.)

**Why the minting call is the wrong place to fix this — corrected against the captured request
(Dec 17).** It is a single-entry decision ("is this new?") that requires cross-entry knowledge
("did I see this being 15 turns ago?"). The earlier framing said the two halves are never in the
same context because the roster is names-only and "the identity evidence lives in descriptions the
prompt does not show" — **that claim is false**, and the captured request proves it: `cfaa2af9`
(s122 turn-031, 2026-12-16 01:23:25 UTC, response `["Orrel"]`) carries Old Ash's full description
block in the 135,271-char system context (**"An elderly man who blocks the Hakari twins' path...
His left forearm is hidden beneath a wrapped sleeve. He speaks in grunts..."**), and the
narration in the same request labels the reveal in one message (§64: *Old Ash stops at a basalt
slab...* → *"Lit by hand, every dusk," **Orrel grunts*** — the bridge verb "grunts" matching
"speaks in grunts"). So the model had the description, the reveal, and the name — what the prompt
never did is **ask the identity question**: it asks only "what's new" and points the DUPLICATES
rule at a names-only list. The defect is question framing, not information availability, which is
what motivates the query restructure (ordered questions + typed per-name response records) rather
than a payload change. The roster being names-only is still true, and irrelevant to availability:
the typed record only needs the model to *name* the key (roster suffices) and *judge* identity
(system context sufficed here). Lexical determinism cannot close it either: the
`reidentify` token-subset gate shares **zero** tokens between "Old Ash" and "Master Orrel Vance",
which makes this the third measured instance of that gap (partial-name duplicates like "Master
Vance" are caught; non-contiguous splits are not).

So the useful question is not how to word the prompt but how to move the decision somewhere it is
structurally cheaper. Four routes, ordered by how far they sit from the mint-time decision:

| # | Route | What it does | Fixes | Status |
|---|-------|--------------|-------|--------|
| 1 | Mint placeholders in the scene cast, not the entity registry | a per-scene label never becomes a stable entry; the canonical entry appears when the story names the being | prevents | promising, **gated on R10** |
| 2 | Near-duplicate description scan, post-hoc | one deterministic pass per subject over existing entries' prose | recovers | **the offline measurement to run first** |
| 3 | `same_as` pointer, merge lazily at retrieval | an additive, reversible link instead of a rekey-and-rewrite | recovers | desirable once 2 finds the pair |
| 4 | Provisional marking of minted placeholders | one underscore field so later passes can highlight them | mitigates | cheap enabler only |

Route 1's honest cost is the one already rejected under policy-B terms: a presence that never
receives a name has no home. The asymmetry has partly shifted — R10 now exists and the message
index retains verbatim history — but s122 measured **0 of 2,669** docstore nodes carrying
`scene_id` (s606 measured 297), so R10's anchor hop is unproven and this route cannot be built
until that is. Constructed carefully it is still the strongest of the four, because it turns a
merge problem into a non-problem.

**Route 2's field set, and why it is a flat list.** The scan needs to know which fields
constitute an entity's identity surface. Three declaration options, and only two are worth having:

- **Derive it** — every `str`-typed field on the dataclass. Zero schema additions and fully general,
  but it over-includes in a way that matters: it pulls in `status`, which was measured locational
  8/8 on s122, and two characters sharing a location is *not* identity evidence — it is a
  false-positive generator. Rejected.
- **Declare a flat list in defaults** — `identity_fields: ["description", "biography"]` on
  Character/Element/Group, with dict-shaped values (`properties`, `attributes`) concatenated by the
  reader. Schema-driven, no per-subject Python, each type declares only what discriminates.
- **Piggyback the render layer's field lists** — `format_templates.json` already carries per-subject
  field sets for the STABILITY rule. Possible, but it couples a data concern to a file that changes
  for visual reasons. Rejected.

The likely objection to the flat list is that it cannot express a nested path (`foo.bar.baz`), so it
"only really works on top-level fields." That is not a limitation here, because **no
identity-relevant field in this schema is nested**: Character is `description`/`biography`/`traits`/
`voice`, Element is `description` plus `properties`/`attributes` (dicts needing value concatenation,
not descent), Group is `description`/`status`. A dotted-path language would solve a problem this
problem does not have — and if a nested identity field ever genuinely appears, the codebase's
existing move is to lift it (`held_by`/`owned_by` were promoted to edges for the same reason), not
to invent a path parser. Rejected alongside: any `foo.bar.baz` path grammar.
**Probe built and measured (Dec 16, `benchmarks/dedup_probe.py`, CPU-only, 13 runs on disk plus a
synthetic fixture).** The question was whether a description-near-duplicate scan can catch the
Old Ash / Master Orrel Vance class without an LLM. It can — with one correction to the design.

Results, per run, top unvetoed pair and its IDF-cosine score:

| run | top pair | score |
|---|---|---|
| s122 (`56b797bb`) | Old Ash ↔ Orrel | 0.607 |
| s114 (`d489fbca`) | Old Ash ↔ Orrel | 0.556 |
| s120 (`fc3a38d7`) | the broad-shouldered figure ↔ the man at the annex door | 0.646 |
| s120 (`fc3a38d7`) | Orrel ↔ "Orrel signs the Trial rolls." | 0.494 |
| s100 (`5b38d9e8`) | Mirelle Teague ↔ the girl with the leather pouch | 0.553 |
| s627 (`9f35ce03`) | the Warden ↔ the woman with the cane | 0.606 |
| s625 (`9c690aae`) | the hooded figure ↔ the presence in the dark | 0.550 |
| s115 (`864ad356`) | Examiner ↔ Hesper Lowe | 0.366 |

Eight of thirteen runs surface a real duplicate pair, including the s615/s616 case the doc opened
with (Examiner ↔ Hesper Lowe, at the lowest score of the set) and the Old Ash/Orrel pair in two
independent runs. The scan is genuinely recall-competitive with the problem it is aimed at.

**The correction: no threshold separates duplicates from siblings, and no metric fixes it.** On
the synthetic fixture the weakest true duplicate scores 0.498 while the Hakari twins score 0.588
— the twins sit *between* the two true duplicates. Across thirteen real runs true duplicates
range 0.206–0.747 while the twins range 0.243–0.588, so the distributions overlap and any
threshold that catches the weak duplicate also merges the twins, which would destroy the premise
of the story.

Measured side by side on the synthetic fixture, all three candidate metrics rank the twins above
the weaker duplicate: IDF-cosine 0.588, Jaccard 0.516, difflib ratio 0.802. On the real s122
roster none of them does (duplicate 0.624/0.416/0.054 vs twins 0.442/0.361/0.024). So the
ordering problem is **metric-independent** — it is not that the wrong similarity function was
picked, it is that similarity is the wrong instrument for this distinction. IDF is kept anyway
because it makes the scores comparable across roster sizes (the twins move 0.476 → 0.544 between
a 4-entry and a 23-entry roster), which is what lets the candidate list be ranked rather than
thresholded at all; difflib's character-level ratio is discarded as uninformative on
description-length text (0.054 on a true duplicate).

**What does work is one deterministic signal: reciprocal name mention.** Second pass, quantified
over fifteen runs (each run's final character snapshot, veto applied before ranking):

- **12 veto firings, 12 of them the twins** — and **0 runs where the twins survive to the top
  unvetoed slot**. The one signal that reliably stops the worst merge is the one signal that is
  cheap and deterministic.
- **2 firings on other pairs, 1 of them wrong.** `Bran Gale` / `Mirelle` (s122) is correct — two
  distinct classmates whose descriptions name each other. `the woman with mismatched eyes` /
  `the woman with the cane` (s627) is a genuine error: two clause keys for one entity, whose
  near-copy descriptions contain each other's clause words, so the veto reads them as siblings.
  That is the shape the veto cannot see, and it is exactly the pair the token-subset gate *does*
  catch (both keys are clause-shaped, so the union of the two candidate sources covers it).
- The top unvetoed pair is a real duplicate or leaked junk in **13 of 15** runs — including three
  runs whose top pair is a leaked-roster placeholder (`${currentEntriesList}` / `Here is the
  current list`) or a sentence-fragment key, which are genuinely duplicate entries the minting
  gate should never have created.

**What does work is one deterministic signal: reciprocal name mention.** The Hakari twins'
descriptions each name the other ("sharing every physical sight... with her twin sister Kira"),
because two distinct people with a relationship describe each other; two entries that are one being
do not, because the duplicate's description never invents the other key. The veto fires on 7 of 7
runs where the twins would otherwise be the top pair, and never fires on a true duplicate in the
fixture or in the thirteen runs. It is the highest-cost false-positive class, so it earns a
dedicated signal rather than a threshold.

**Verdict on 3.7 question 2: justified, but only as candidate generation.** The scan's role is to
produce a ranked, veto-filtered candidate list that feeds the `reidentify` gate — the LLM decides,
exactly as 3.5 already established — not to gate anything itself. What is *not* justified is a
deterministic yes/no on the score. Route 1 (placeholders in the scene cast) remains gated on R10's
anchor hop being unproven (0 of 2,669 nodes `scene_id`-stamped on s122), and route 3 (`same_as` +
lazy merge) is unchanged: cheap once the scan finds the pair.

**Implemented behind an opt-in flag (Dec 16, unvalidated live).** `_description_candidates` in
`agents/data_summarizer/parsing.py` produces the ranked, veto-filtered candidate list;
`DSReidentifyMixin._reidentify_candidate_set` unions it with the token-subset candidates and
`_reidentify_check` asks the existing YES/NO gate on each. Three deliberate choices:

- **`reidentify_description_scan` defaults to off.** The probe's verdict was candidate
  generation, not detection, and an unvalidated gate must not fire in production. Same pattern as
  3.7's sibling: `freeze_scene_prefix`.
- **The log line records the score when a content candidate reaches the gate**, so a validation run
  can measure how often the scan would have fired and on what — which is the measurement that
  decides whether to flip the default.
- **`identity_fields` is declared on `CharacterMap`/`GroupMap`/`ElementMap` defaults**
  (`["description"]`), not hardcoded in Python, so the same code serves all three entity types.

Verified on the real s122 snapshot: `Old Ash` proposes `Orrel` at 0.624 (the token-subset gate
returns nothing for this pair, because they share no name token), `Orrel` proposes `Old Ash`
symmetrically, and neither twin appears in the other's candidate list.

The field-set question settled in the doc above is unchanged by the measurement: `description` is
where the signal lives, dict-shaped fields contribute values, and the flat declaration is enough.
A corollary the probe adds: IDF must be computed over the roster being scanned, because a bare
Jaccard reverses the ranking, and a four-entry roster scores the twins at 0.476 where a
twenty-three-entry roster scores them at 0.544 — the absolute number is not portable between
rosters, which is a second reason the threshold cannot be fixed.

**Post-mint placement: the gate moved from in front of generation to after it (Dec 17, unsoaked).**
The first prototype put the content gate where the subset gate already sits — before generation, on
the proposed name. Measured on the real s122 turn_031 case, pre-mint is the wrong side of the write:

- The only proposed-side text that exists pre-generation is the scene narration, and it does not
  bridge. Proposing `Orrel` with turn_031's narration against the pre-mint roster ranks the true
  pair at **0.14 (noise, and not in the top three at all)** — while a *sibling* control (proposing
  `Kira Hakari` with the same narration) tops at **0.36**. Any threshold that catches the true pair
  fires first on siblings.
- The reciprocal-name veto drops the true pair outright once the narration names both, which the
  reveal turn always does.
- Post-generation the numbers reverse: the generated descriptions rank the true pair **0.61–0.64,
  rank 1, veto silent** — the descriptions are the fingerprint, not the narration.

So the gate now runs after the entry is written (`discovery.py`, immediately after the `data[...]`
assignment) and reuses `_reidentify_check`'s existing arbitration and `_apply_reidentify`'s alias
fold, accepting only the fold direction (the established entry survives, the new name becomes an
alias, the mint is dropped). A re-key is refused because pointers and the frozen prefix already
hold the established key — that stays 3.5's decision. A score floor (`POST_MINT_SCAN_FLOOR = 0.30`)
sits below every measured duplicate and above the measured narration noise, and the log records the
score on every firing and every below-floor proposal so a soak can measure the distribution rather
than trust the number.

One consequence recorded honestly: **as committed, the scan was unreachable.** `_reidentify_check`'s
only call site is pre-generation, where the proposed key is not yet in the roster, so
`_description_candidates` returned `[]` and the flag did nothing. The post-mint wiring is what makes
the committed mechanism fire at all.

Also recorded from the seven-repo comparison fanout (memory_comparisons.md is ~1 month stale; treated
as a guide only): four of seven systems make the add-vs-existing decision content-conditioned
(TunnelVision cosine/trigram over title+content with a **redirect mode that declines the write and
forces Update or `force=true`**, OpenVault's 4-tier ladder, Graphiti's LLM dedupe tier, Talemate's
full-state refresh prompt). DSS's names-only mint roster was the outlier, and Talemate is its closest
relative: the same LLM-check-plus-exact-key shape, the same failure ("Bob" vs "Bobby" near-misses
unmerged), and no merge path at all. Luker validates the `identity_fields` flat-list choice
(per-type declared key columns, prompt rule mirroring the code rule) and supplies the best merge
shape found — archive-with-replacement with `supersededBy` + edge re-point.

**Sequence, and where the complexity actually is.** Route 4's full chain — provisional marking, the
new pass highlighting them, `reidentify` gaining a trigger from the pass — is more machinery than
the problem needs, and the expensive coupling is the last link. Drop it: route 2's scan is
deterministic and runs over the same roster, so **the scan can feed `reidentify` directly**, with no
LLM pass existing at all. What survives is the flag (one underscore field, invisible to the LLM),
the scan, and a prompt improvement to the existing dedup pass that highlights marked entries.

**What would settle it, before any of this gets built.** Route 2 is the only one of the four that
can be evaluated right now with no LLM, no soak and no schema change. One offline probe over runs
already on disk — s122's final roster, plus s605/s615/s616 for the known failing pairs — running
the near-duplicate scan over the declared field set and reporting pairs found and false positives.
If it finds the Old Ash/Orrel pair and nothing else, route 2 is justified and route 3 follows
cheaply. If it does not find it, the description set is the wrong fingerprint and the answer is
route 1 gated on R10, which is a measurement of a different thing entirely. Either outcome is data,
which is what the last three ranking-input mis-callings had too little of.

### 3.7a Query-side identity resolution — implemented (Dec 18, awaiting soak)

The query-side pass was built after the s122 capture proved the model already had the identity
evidence (Old Ash's description in system context, the reveal in the same request) and minted `["Orrel"]`
anyway: the prompt asked only "what's new" and never asked the identity question. So the fix is
question framing, not more payload.

**Prompt (Character/Group/Element `new_entry_query_prompt_template`).** Three ordered questions —
whose identity was revealed this scene → who else should be merged → who is genuinely new — with
one typed record per name: `{"<new name>": {"type": "reidentify", "value": "<existing entry>"}}`
or `{"<new name>": {"type": "add_new"}}`. The reidentify record's semantics are stated in the prompt
itself: the value entry is re-keyed to the key and the old key rotates into aliases. The seven event
branches keep the flat array.

**Parser (`_extract_entry_records`, parsing.py).** Accepts the typed record, the
`{"new": "old"}` shorthand, and the legacy array, returning `(reidentify, add_new, structured)`.
A malformed record degrades to `add_new` — minting is the guarded path (deterministic filter, token
subset gate, post-mint content gate), while guessing at a broken merge would silently drop a being.

**Wiring (`_execute_mint_reidentify`, discovery.py).** Records execute before generation, so a
resolved identity costs zero generation calls. Both-existing names merge by alias (the established
entry keeps its data, the other name is absorbed) rather than re-keying onto a taken key. A value
naming no existing entry falls back to minting the name.

**Not done:** no config flag. The response shape decides the path, which is the requested design, but
it also means the template change is unconditional for entity maps and a same-seed relaunch would mix
prompt regimes — validation must use a bumped seed (any existing state root would resume under the
new prompt). Control: s122 (the Orrel false mint) and s125.

**Falsifiable for the next run:** `Identity resolved in 'characters'` lines appear and the Orrel class
is suppressed (no second entry minted for a revealed name); generation calls per scene boundary drop
on merge turns; no new traceback class; events branches still answer flat arrays without parse
failures.

## 4. World knowledge

### 4.1 Rules as deviations from real life

Evidence:

- `general_info.rules` never changed after turn 0. All 3 entries are seed values, and two are genre constraints rather than world rules ("No fantasy elements", "No soft-science hand-waving").
- The story did contain world mechanics, scattered across other subjects: the Vault "requires specialized credentials", and a failed handshake triggers a sector override, then a secondary relay, then patrol redirects. A regex scan of the turn-99 state found 58 rule-like sentences outside `rules`. Most are narrative noise and a handful are genuine. A heist will not produce a few dozen, so that volume has to come from world-building.
- `general_info` took 1,624 s (5.2% of DSS time), 953 s of it decode.

Causes:

- **Wrong input.** The run's `GeneralInfo` fires a path patch and a full-JSON rewrite on every scene boundary. The rewrite's only story input is the last scene summary (1–3 sentences), which compresses away mechanics. *(Since replaced: the full-rewrite `perform_update` trigger was removed; only `query_branch_for_changes` entries remain.)*
- **Nothing prompts for rules.** The patch call only nudges toward empty fields, and `rules` is not empty.
- **The placeholder pulls the wrong way.** Its examples are fantasy-style ("mana crystals") and it says "nothing character-specific".
- **Seed and schema drift.** The repo's `initial_population` prompt mentions only `writing_style`, `tone` and `themes`, and the run's schema fires `on_new_scene` (patch plus rewrite) where the repo example fires `always` (patch only). See the open questions.

Shape: key rules by slug, not list position.

```
rules: dict[slug, Rule]
Rule:
  text:   str    # at most ~20 words; a deviation from real-world expectations
  domain: physics | technology | biology | economy | law_institutions
          | social | travel_comms | environment | knowledge | meta
  scope:  global | <location or faction>
  source: stated | demonstrated | inferred   # 3.2
```

Use `domain: meta` for genre and tone constraints. They constrain the narrator and are not world facts.

Recommendations:

1. ~~Seed pass at creation.~~ **DONE** `9e93e070`. A dedicated `on_new_scene` trigger with a rules-focused `query_branch_for_changes` (see `rules_query_prompt_template` in `GeneralInfo`) now harvests world rules on every scene boundary. No one-shot seed pass needed — the first scene boundary populates the initial rules, and subsequent boundaries add new ones. Rides on existing trigger + action infrastructure (zero code). **Shape migration done:** `rules` is now `dict[str, WorldRule]` with structured fields (`text`, `domain`, `scope`, `source`).
2. **Frame rules as deviations.** Use the test "would a reader who knows the real world get this wrong without being told?" and drop the fantasy examples. Real life is the baseline.
3. **Replace the full rewrite with scoped patches** for `synopsis`, `main_objective` and rules. The rewrite regenerates ~500 tokens to change a sentence or two, and it risks silently rewording or dropping seed rules.
4. **Harvest from verbatim exchanges, not summaries.** A regex prefilter ("requires", "only if", "triggers", "cannot", "must") decides whether the harvest call runs, instead of an LLM gate. Run it every N scenes or at chapter boundaries.
5. **Promote candidates.** Hold harvested rules as `inferred`. Promote on a second sighting or an explicit statement.
6. **Retrieve by scope.** At ~12–20 tokens each, 40 rules cost ~500–800 tokens, so include them all until the list grows. After that, always include `meta` rules and retrieve the rest by scope and scene relevance.

### 4.2 Epistemics

Characters acting on things they shouldn't know are the most visible roleplay memory bugs, and nothing in the schema models knowledge.

```
KnowledgeItem:                       # one shared `knowledge` subject
  fact:          str                 # one atomic statement
  type:          fact | secret | suspicion | rumor | lie | revelation | plan
  status:        active | confirmed | debunked | resolved
  source:        Source              # witnessed | stated | demonstrated | overheard | inferred
  importance:    Importance          # score (0-100) + reason + faction

Cross-entity links (on the connecting side):
  Character.knows:  dict[str, EpistemicStance]   # key=item slug, value=stance
  Group.knows:      dict[str, EpistemicStance]
  Scene.learned:    dict[str, EventKnowledgeRole]  # key=item slug, value=scene's role

EpistemicStance:    knows | believes | suspects | spreading | sees_through
EventKnowledgeRole: established | reinforced | challenged | debunked
```

- **Item is self-contained.** `type` (what kind of knowledge) and `status` (narrative lifecycle) are orthogonal axes. A suspicion that gets confirmed is `type: suspicion, status: confirmed`. A secret that gets exposed is `type: secret → revelation, status: resolved`.
- **Links live on the connecting side.** Character/Group carry `knows` (who knows what, and with what stance); Scene carries `learned` (what the scene established/challenged). The item doesn't point outward. New characters just add their `knows` entries without retroactively editing item lists.
- **Stance is typed.** `EpistemicStance` is a `field_options`-constrained alias — the LLM gets a hard `enum` in the prompt. `believes` vs `suspects` vs `sees_through` distinguishes epistemic posture toward the same item.
- **Memories (deferred):** a per-character "Memories" layer (what they *remember experiencing*, the prose/experiential view) is not an independent generation target. It falls out as a derived prompt-build projection from `knows` edges + milestone participations (7.1) + `_history` entries (3.1). No extra LLM call. The structured data is the source of truth; prose is a view.

**Consumption.** The `Knowledge` subject was generated but never rendered for the writer: `RetrievalContext` had no `knowledge` field, `retrieve_context` never populated one, and `context_engine` skips any `_context_order` type whose attribute is `None`. That is fixed. The structural cause (a new subject is silently dropped unless the retriever has bespoke code for it) is addressed in `retrieval_plan.md` R1. What remains is the shape of the rendering:

- **Show the stance of every character in the current scene,** computed in code: `knows: A, B | suspects: C | unaware: D`, where `unaware` is the scene cast with no edge to the item. The writer then sees who must not act on a fact, which is the Leak probe's pass condition. Smart-Memory tags `unaware` explicitly per character; deriving it from a missing edge avoids a generated field.
- **Select items** first by an edge to a scene character, then by importance and status (`active` and `confirmed` before `debunked` and `resolved`), inside a budget set by the shared scorer (`retrieval_plan.md` R8).
- **Omit** items with no edge to any scene character, rather than showing them unfiltered.

**Measured on s142 (turn_100): nothing filters knowledge today, and the edges are dead in the graph.**
139/139 entries rendered (29,947 chars = 11.7% of the 255 KB context). Three independent gaps:
(1) `context_retriever.py:2080-2082` assigns the whole subject (`result.subjects["knowledge"] =
self.knowledge`) and the template loops every entry — no `_get_relevant_entries`, no cap;
(2) decayed-importance scoring never sees knowledge — `_unified_entity_aggregation` is called with
`all_data = {Character, Group, Event, Element}` only, and `KnowledgeItem.importance` (139/139 scored,
min 18 / p50 38 / max 60) is printed, never used to select (a 40 threshold cuts 71/139);
(3) knowledge is not a graph node at all — `context_engine.py:987-993` omits `Knowledge` from
`schema_classes`, and even with it added the `knows` edges still don't appear because
`_build_from_schema` reads `relationship_format` from the container alias class (`Characters`,
`Groups`), which omits `knows` (declared only on the entry classes `Character`/`Group`). Rebuilt from
the s142 snapshot: 183 nodes / 617 rels / 0 knows; with `Knowledge` added: 322 nodes (+139 knowledge)
/ 617 rels / still 0 knows. The data has 124 character→knowledge and 10 group→knowledge `knows`
edges. The relevance dispatcher's anchor map is also hardcoded to Character/Element/Group, and
`Knowledge` declares no `relevance` signal list.

Verify with the Leak and Knowledge render probes (9).

**Implementation:** `Knowledge` wrapper with `KnowledgeMap` (`dict[str, KnowledgeItem]`). Triggers: `on_new_scene` → `[add_new, perform_gate_check]` on `KnowledgeMap` (creation), `query_branch_for_changes` on `Knowledge` (modification). `Source` alias with `field_options` (5 values). `EpistemicStance` alias with `field_options` (5 values). `type` and `status` use `field_options` in KnowledgeItem defaults. `score_range: [0,100]` on Importance. `knows`/`learned` declared in `relationship_format` on wrapper classes (`Characters`, `Groups`, `StoryEvents`) for entity graph edge extraction — the string-value branch in `_process_relationship_dict` handles `dict[str, str]` edge labels. Format template renders entries with type/status/fact/importance/source. Schema-driven subject discovery — no code changes needed for the subject itself.

### 4.3 Plans

A plan is a forward-looking knowledge item: what a character intends to do, as opposed to what they know. All existing `type` values are backward-looking (what is known); `plan` is the first forward-looking type.

Lives as `type: plan` on `KnowledgeItem` — no new subject, no new dataclass. The existing infrastructure already models everything a plan needs:

| Need | Existing field |
|------|---------------|
| What the plan is | `fact` |
| Lifecycle | `status` (`active` → `resolved` / `dormant`) |
| How it's known | `source` (`stated` / `demonstrated` / `inferred`) |
| Who knows about it | `knows` edges on characters/groups |
| How important | `importance` |
| When established | `learned` edges on scenes |

Rides on the existing `on_new_scene` → `add_new` trigger. Zero new LLM calls.

**Open question — granularity:** `plan` vs `intention` vs `idea`. A plan implies commitment ("I will forge the credentials"), an intention is pre-commitment ("I want to get into the vault"), and an idea is unstructured ("what if I could just walk through walls?"). The baseline implementation uses a single `plan` type. If the data shows characters expressing pre-commitment intentions that don't rise to plans, a second type (`intention`) can be added later. The `status` lifecycle already distinguishes `active` (in progress) from `dormant` (shelved/abandoned), which covers most of the plan→intention axis. Defer the split until a soak run shows the LLM conflating the two.

### 4.4 `plans` as a sibling map (restructure)

`type: plan` (4.3) shipped as a KnowledgeItem type, and the s594–s610 runs show it was the weakest fit in the epistemics design. A plan is not *knowledge*: nobody "knows" a plan exists, someone **holds** it, and knowledge items model the wrong edge for that (`knows` says "is aware of the fact", not "is executing the intent"). Two consequences in the data: plans arrived with `knows` edges that read as awareness rather than ownership, and the single `fact` string cannot carry the structure a real plan has (steps, contingencies, what blocks it).

Restructure: a `plans` map inside the Knowledge subject, beside `entries`:

```
Knowledge.plans: dict[str, Plan]        # sibling to Knowledge.entries

Plan:
  objective:    str                     # the want, one sentence
  steps:        list[str]               # ordered, capped (8); coarse, not micro
  status:       active | progressing | blocked | abandoned | completed
  horizon:      scene | arc             # when it is meant to resolve
  blocked_by:   str | null              # external obstacle or a knowledge secret
  source:       Source                  # stated | demonstrated | inferred (3.2)
  held_by:      list[str]               # who is executing it (usually one)
  known_by:     list[str]               # who is aware of it (may be a subset of held_by)
  target:       str | null              # optional reference: scene/chapter/arc entry this resolves against
```

- **`held_by` vs `known_by` separates the two edges the item model conflated.** The executor is deterministic (<SECRET_07d66d02>; `known_by` is the epistemics question and stays bounded like `knows`.
- **`steps` is `list[str]`, appended and capped,** not a keyed dict: a plan has ordered steps, order is the information, and an index-addressed list churns less here than a keyed map of invented step names. The 3.2 flip-flop argument for keyed collections does not apply when append is the only write.
- **No new LLM call.** The existing `on_new_scene` → `add_new` on `KnowledgeMap` gains the `plans` branch; the same call populates both maps.
- **Migration:** existing `type: plan` items move to `plans` with `objective = fact`, `held_by` derived from the entry's `knows` keys, `status` from the item's lifecycle field. One script, no data loss.
- **What stays in `entries`:** a *secret* that a plan exists is still a knowledge item, and the epistemics layer continues to model who knows about it. The plan itself is the intent, not the secret.

**Ties to recurring and future events:** the tie runs through the existing event spine, one-directional. `target` may reference a scene, chapter or arc entry (the deterministic `end.*` / `_starting_*` / `_ending_*` fields make "planned against scene N" computable without a new scheduling concept), and `horizon: arc` already aligns with chapter/arc boundaries. What is *not* added: recurrence. A beat is a one-shot; a recurring event is a pattern (a weekly ritual, a patrolling guard), not a schedule, and encoding cadence in the plan model would make plans carry event semantics. If recurring events are wanted later, they belong on `StoryEvent` (a `cadence` enum on the entry), reachable from a plan via `target` — not inside `Plan`.

Verify with the existing Leak and Knowledge probes (9) plus one new: plant a plan at a scene boundary, complete it three scenes later, and check that the plan's `status` advances, its `held_by` stays single, and no knowledge item was minted to carry it.

**Horizons — measured on s142, and the shape I'd argue for.**

- `objectives` / `main_objective` is dead, not a channel being eclipsed: `main_objective == ''`,
  `objectives == []` in all 101 turns (same root cause as the never-written `synopsis` — general_info's
  `on_new_scene` is `query_branch_for_changes`, so every field logs `Skipping update
  (trigger_update=False)`).
- `goals` is live but tactical and monotonically accumulating: 15 → 22 → 45 → 49 → 59 goals over the
  run, **horizon scene 45 / arc 1**, never pruned (Soren alone has 27 at turn_100, the oldest from the
  opening scene). **13/59 (22%) are null-valued** (slug only, no `want`/`horizon`/`source`). Goals
  render only above `importance_detail_threshold` (50): in turn_100 only Kira (85) and Soren (80) got
  the full block with `Goals:`; the other 6 rendered characters got one-line roster entries.
- `type: plan` items in s142: 0 — the 4.4 migration is a no-op on current data.

So a plan is goal-shaped and held by the same character that holds goals (`held_by`), while 4.4's
argument that it is not *knowledge* still holds. Putting it in `Knowledge.plans` splits one
character's forward-looking state across two subjects; extending `Goal` (add `steps`, `status`,
`held_by`/`known_by`) keeps it in one place. Do **not** add short/medium/long as a third vocabulary —
`horizon: scene | arc` already exists on `Goal` and is re-declared on `Plan`, and the doc's own
`target` (scene/chapter/arc ref, with deterministic `end.*` / `_starting_*` / `_ending_*`) makes
"when it resolves" computable, so short/medium/long is a derived bucket, not a field. Keep meta
plans out of the character-held map: story-world plans are `held_by` characters, writer-side
directives are `general_info`'s job (currently dead).

Placement: after `current_scene_now` / `entity_current_state`, inline, `stability: turn` — plans are
per-turn state like HP/conditions, and the scene-stable head is the prefix-cached region, so a
per-turn block in the head would bust the cache every turn.

Open risk to settle first: goals already grow with no lifecycle (22% null, 27 on one character); a
`steps` list appended per scene compounds that, and capping steps at 8 does not bound the number of
plans. The mechanism needs `status` plus a real close/prune path.

### 4.5 Far item: path-bound knowledge items ("everything is a knowledge item")

Idea (far TODO, not scheduled): stop treating `KnowledgeItem` as character-bound and make it the universal carrier. An item may additionally be **assigned to a schema path** — `subject.entries.entry.attributes.attribute` — so any structured value in state can carry provenance, confidence and lifecycle instead of being a bare string. This is the natural endpoint of 4.2's cross-entity links (edges already run entity→item; this inverts ownership so items can point at data), 3.2's `source` convention (the attribution layer already shared), and R10's anchor resolution (an item bound to a path resolves to the same archival units the retriever already walks).

**Open decision — the binding syntax.** The TODO note says "including commas and wildcards". Commas and wildcards are string micro-syntax: they force parsing, cannot be validated per element, and `list[str]` is the shape this schema converges on everywhere else (the `Text`→`str` migration was needed partly because shape decisions made early are expensive to unwind). Draft assumption: `paths: list[str]` of exact dotted paths, validated element-wise against the real data tree, with no wildcard in v1. Multi-binding is then data, not syntax. **If wildcards are wanted later, they belong as a separate resolution stage in the validator, not in the field.**

Three blockers that make this a far item rather than a near one:

1. **Routing is the hard part, and it does not exist yet.** An item bound to `characters.Soren.attributes.courage` must react when that value changes: sync, mark stale, or nothing — and that is the same reference-routing machinery `reidentify` (3.5) needs. Building 4.5 before 3.5 means building that machinery twice.
2. **Write-side explosion.** If items can attach anywhere, every candidate location becomes a minting site. The junk-entity minting problem (s605 measured 10 of 14 post-cast character entries unusable) would gain a new vector; the gate must be at least as strict as the entity gate, and the minting gate is not built yet.
3. **Consumption is unproven.** Nothing currently reads `attributes` with provenance attached. The 2 principle ("add a field only where something consumes it") applies to a whole feature: R10's reach-back is the plausible first consumer, and it is one soak old.

Sequencing: 3.5 (`reidentify` + `alias_field`) → minting gate → then 4.5, where it becomes a generalization of machinery that already exists rather than a new subsystem. The R10 entry in `retrieval_plan.md` is its planned first consumer.

### 4.6 In-world lexicon (a gloss field, not a subject)

Evidence:

- The schema already has three orthogonal axes, and a dictionary would be a fourth. `Element.kind` is item / location / resource (the **referent** axis — a thing). `KnowledgeItem.type` is fact / suspicion / secret / rumour / revelation / plan (the **epistemic** axis — a proposition). `WorldRule` is the **rule** axis. A dictionary is the **lexical** axis: a term, its in-world sense, and how that sense diverges from the real-world one. A term is not a thing, so `elements` is the wrong home on axis grounds alone.
- `knowledge` is where in-world terms land today, and it fragments. On the 86-turn run (turn_085 snapshot, 44 entries) the term "seen fire" is spread across **five** entries, each keyed by a truncated snake_case sentence up to 64 chars, each carrying an epistemic status that has nothing to do with what the word means:
  ```
  seen_fire_requires_observation_before_form   seen_fire_is_a_seal_not_a_punch
  seen_fire_requires_watching_the_space_left_behind
  seen_fire_requires_the_weight_of_observation_to_manifest
  seen_fire_is_a_mold_that_fills_the_void
  ```
  Five roster rows, five prompt-cost rows, five retrieval names, five chances to desync. *(First read was 66% of 44 and was wrong: that bucket was a clustering artifact — "the_*" is not a term. A systematic family scan over the same snapshot — grouping entries by their leading token pair — finds **7 of 44 (16%)**: `seen_fire` 5 plus `the_maze` 2. `kuroha` does have its own 3 entries, but they do not share a leading token pair with anything, so the scan's headline is 7, not the "~8 of 44" this section previously claimed. The corrected number is the one to use; the direction is unchanged.)*
- `kuroha_*` is three entries carrying a **Character's** combat style — the same absorption symptom from the other direction: knowledge is taking content that belongs to another subject.
- **This run's character roster is itself junk-heavy**, which matters for reading any number above: the same 9f35ce03 snapshot's roster includes `the braided girl`, `the next applicant`, `the girl in the back`, `the scribe boy`, `the boy in the corner` and `the woman with mismatched eyes` alongside the legitimate `Hesper Lowe`, `Bran Gale` and `Warden`. A name-keyed scan confirms these are minted entries, not my matcher (shared-substring hits like "the" ×24 are artifacts and were discarded). So the fragmentation is real but sits on top of a broader roster-quality problem, and 7-of-44 is measured against a polluted denominator.
- Referents are already well homed, which is what makes an overlay sufficient: `emberroot` is a `resource`, `The Trial Ring` and `the Ember Annex` are `location`, `cracked ember-stone` is an `item`.
- The vocabulary is **emergent, not authored**. The `shounen_twins` premise mentions none of `seen fire`, `kindling fist`, `ash-rank`, `emberroot`, `true flame`, `ember-stone` (0 of 8 checked), and "seen fire" appears in neither the premise nor the notes. Any mechanism that needs the terms declared up front cannot capture them.

Shape: one shared dataclass, reused as a field on the subjects that own referents. The term lives where its referent lives, so there is no new entity class to mint, dedupe, traverse or retrieve.

```python
TermDef:
  term:     str          # the in-world form, spelled as prose spells it
  meaning:  str          # what it denotes in this world (one sentence)
  contrast: str | None   # how the real-world sense differs; None when there is no clash
```

Owners: `Element`, `Group`, `Character`, `WorldRule` — the last is where "seen fire" belongs, as a rule rather than a lexicon entry, so those five knowledge entries collapse into one rule plus its gloss. Do **not** add it to `KnowledgeItem`: an item is already a proposition, and hanging a term on it would re-create the fragmentation this replaces.

Rendering — two channels, and the aggregation is the one that earns its keep:

1. **Inline, per entity.** The entity's own format block appends the gloss. Highest frequency and cheapest, but it competes for the entity block's budget and only lands when that entity is retrieved.
2. **Aggregated glossary at the start of context.** A generic loop over the subjects' `data` collects every `TermDef`, capped and ordered by retrieval relevance. Because the field is shared and the subjects are keyed maps, this is a loop over existing structures rather than a per-subject code path (the convention-driven rule, 2).

Both are optional and independently toggleable; the inline channel can ship first as the cheap half.

Cost: rides the existing `add_new` and `branch_update` calls — the model fills the field when it creates the entry, or patches it when the term's sense is clarified. One to two tokens per entry that has a term. No new call, per principle 1.

**Validate before building.** The question is whether a glossary moves the writer, not whether the schema can express one. Hand-derive a glossary block from the turn_058 state, append it to the captured writer prompt, and replay n=6 with the existing `benchmarks/replay_ab_arms.py`, measuring planted-needle usage and term-faithful usage. If neither moves, neither channel is worth building. About 30 minutes, no schema change.

Open: `contrast` as free text or a short enum (`none` / `broader` / `narrower` / `different`)? Free text reads better in context but cannot be validated. Terms with no referent at all ("seen fire", if it stays knowledge rather than being promoted to a rule) have no owner to hang the field on — they are the only case that argues for a separate map, and the aggregation loop means they can stay unsupported until one appears.

## 5. Characters

### 5.1 `description` split (done)

Evidence: 517 of 576 applied character updates (90%) targeted `description.*`. `Dex.description` reached 71 items (10.9k chars) by turn 99 and `Sable.description` 20 items (4.8k chars). The items were paraphrased situation snapshots appended each scene, not exact duplicates, so hygiene did not catch them. Character calls were the decode hogs: 101 patch calls, ~31 s decode each, 6% no-ops.

Cause: the placeholder asked for "current state, appearance, and how they present themselves", which mixes stable appearance, current status and a history log.

Fix (implemented): `description` holds stable appearance and demeanor, rewrite-only with a soft cap. A separate `status` holds the current situation as a single overwritten string. History lives in events and the change log (3.1).

Follow-up: the same log pattern appears in the `events` lists on elements (`modified keypad`: 49 items, 7k chars) and groups (`Security signatures`: 31 items). Give those a hard cap and let hygiene drop or merge the oldest.

### 5.2 Values

Characters have `traits`, `attributes`, `voice`, `quirks`, `fears` and `preferences`, but nothing that explains why they act. A value with a built-in tension ("the longer you survive, the longer you can help" versus heroic instinct) tells the writer how the character resolves a dilemma.

```
Value:                               # 2–4 per character
  maxim:           str               # in their own words
  drives:          str               # the behavior it produces
  in_tension_with: str | null        # another value, fear or instinct it fights
  source:          stated | demonstrated | inferred   # 3.2
  coping:          str | null        # optional: how they justify breaking it
```

- **Populate at creation** in the existing `add_new` call.
- **Revise rarely,** overwrite-only with a cap, when a `transformation`, `betrayal` or `oath` milestone is created (7.1). Otherwise it becomes another `description`-style log. The change log then shows value drift, which is character development.
- **`coping` is optional.** It feeds inner monologue and dissonance and is the easiest part to over-generate.
- **Writer context:** one line, only for characters in the current scene.
- **Cost:** ~100–200 tokens per entry, small next to a ~3k-token character entry.

How it fits with nearby fields:

| Field | Lifetime | Role |
|-------|----------|------|
| Values | Stable | Why they act |
| Goals (5.3) | Short-term | What they want now |
| `fears` | Stable | Negative driver |
| Knowledge and secrets (4.2) | State | What they know and hide |
| `voice`, `quirks` | Stable | How they sound; a literal catchphrase belongs here |

Groups: skip a motto field. `purpose` and `culture` already cover it, and in the sample the three corporate groups have near-identical text. For factions with real ideology, add `red_lines` (what they will always or never do), which predicts reactions better than a motto.

### 5.3 Goals

Short-term intent separates a character that reacts from one that acts.

```
Character.goals:                     # 1–3 per character, overwritten
  - want:       str
    hiding:     str | null           # links to knowledge.secret_from
    blocked_by: str | null
    horizon:    scene | arc
    source:     stated | demonstrated | inferred   # 3.2; inferred goals are often wrong
```

Fold the update into the scene-boundary call, not per-entry patches. `hiding` and `secret_from` should reference the same facts.

### 5.4 Spatial and physical state

`current_scene` tracks where characters are now. The gap is where they are when not in the scene, and the system must not hallucinate movement.

- **`last_seen` in code.** IMPLEMENTED as two derived axes on `EventParticipant` and `compute_last_seen`, zero LLM calls, nothing persisted (same contract as `_stale_entities`):
  - `EventParticipant.present: bool` — the party is ACTING in this scene (live, by relay, writing, or video call) as opposed to merely being referenced or discussed. Required, not `bool | null`: a null field lets the LLM dodge the question, and the question is the whole value of asking it. **`participants` only** — `setpieces` got its own `EventSetpiece` struct (`{importance}`) because `present` asks a question with a real answer for people and groups and none at all for props, so requiring it there would spend the archive's densest field on an invented answer. Breaking change, no back-compat alias, consistent with the `cast_map` rename.
  - `present_scenes` — scenes they acted in, tail-capped at 3, so the writer can say what the last few scenes were rather than only the most recent.
  - `last_known` / `known_since` — most recent scene **or offscreen** carrying any reference, regardless of participation. A scenes-only scan drops off-stage characters who are being talked about, which is precisely the case this axis exists for.
  - `scenes_since` is a subtraction against `current_scene._scene_number`, not a walk.
- **Rendering split.** Roster line carries the single value only (`; last in a scene 2 scenes ago ("Title")`); the tail and `last_known` live in the detail tier (importance ≥ 50), each as its own line. Derived text carries **no edit pointer** — the `<<<` convention means "this came from here, edit it here", so a derived block must not carry one or it teaches the LLM to write to it. Applies to `characters` and `groups`; groups will not populate until the LLM starts listing groups as scene participants (same self-healing migration `present` grants characters).
- **Scene order is authoritative, not assumed.** `sorted_event_keys` orders by the archive-stamped `start._message_node`, because `merge_underscore_preserve` rebuilds a dict in the NEW data's key order — a full-rewrite branch update takes whatever order the LLM emitted, so insertion order is one LLM whim away from silently inverting every `last_seen` derivation. Entries with an unreadable node sort last preserving relative order; the fallback is unknown, not first. Measured on 912 snapshots / 34 max scenes / 17,665 participant entries before writing this: zero missing nodes, zero violations — evidence about the current regime, not a guarantee.
- **Surface "last seen at X, N scenes ago," not "is at X."** Optionally downgrade confidence as scenes pass. Only an explicit statement ("Dex left for the docks") sets a new location, and that comes from the scene-boundary call.
- **Location stays out of scope, deliberately.** `EventParticipant` records attendance, not location, and one scene spans multiple locations (the twins under the arch while the Examiner is at the gate), so any single place claim would be fabricated. The doc's earlier `{scene, location, turn}` shape cannot be filled honestly and was not implemented.
- **Physical state:** ~~a small struct on characters and groups (`held_items`, `injuries`, `attire`), overwritten like `status`. Injuries use the severity enum from 6.2.~~ Pick one source of truth for who holds what — **RESOLVED by 5.5: `owned_by`/`held_by` on Element, no Character mirror**, which retires `held_items` outright. `injuries` **folds into 5.6's `conditions`** (an injury is an affliction) rather than getting its own field — two homes for a broken arm, and it strands 6.2's severity enum as an unbuilt dependency. `attire` is now covered by `wearing` on `SceneCharacterState` (5.4a).
- **Place state (candidate):** Smart-Memory's state cards track `hazards`, `accessibility`, `damage` and `occupants` for places, which suits a heist (a sealed door, a tripped alarm, a collapsed corridor). Keep `hazards`, `accessibility` and `damage` as short overwritten strings on location elements. Derive `occupants` in code from `last_seen` instead of storing it. Add it only if the writer context will use it.
- **Small enums:** element `condition` (intact, damaged, lost, consumed). Character `lifecycle` (active, absent, deceased, unknown) only if not already tracked; I did not check.

### 5.4a Scene-scoped `state` + `crystallize` (BUILT, uncommitted pending soak)

Home for the fast-changing physical facts that have no schema home today: outfit, mood, and location. Subject-scoped fast-changing values are the class that produced four measured staleness bugs (`_ending_scene` nulled, `_scene_number` never populated, `_starting_scene` overwritten, goals entries nulled), so the design puts the state on the **scene**, where it self-expires with the scene and needs no burn-down rule.

- **Shape (typed, not free-key):** a `state` field on the three Scene* structs, typed per type — `SceneCharacterState {location: str, wearing: list[str], carrying: list[str], mood: str}`, `SceneGroupState {location}`, `SceneElementState {location}`. `location` **moved into it** (zero Python reads `Scene*.location`; every reference lives in `format_templates.json`, now at the `c.state.location` shape). "current" is redundant inside `CurrentScene`, hence `state` not `current_state`.
- **Entity side:** `Character.current_state = CharacterCurrentState {hp, mana, conditions}`; `Group.current_state = GroupCurrentState {conditions}`; `Element.current_state = ElementCurrentState {conditions, durability}`. `conditions` is consolidated here as the single home across all three (top-level `conditions` removed); `attributes` holds max values (max HP, max durability), `current_state` holds current.
- **`crystallize` (the carry mechanism, settled + built):** a dict-action under `on_new_scene` on each Scene* struct — `{action: crystallize, from: state, target: <subject>.entries[{{ name }}]._last_state}`. At the scene boundary it one-way copies each cast entry's `state` onto the entity's underscore-private `_last_state` (per #1020: stripped from schema/example JSON and LLM output, purely programmatic). Decisions: (1) **no scene-start seeding** — the model has the data in system context when writing the new scene's `start`; (2) **carry everything** — no per-channel policy, staleness self-expires; (3) **supersedes Route 1** — `compute_last_seen` can read location off the archived scene's `state` (or the entity's `_last_state`) instead of a `cast_map` extension.
- **attire gap closed:** `wearing` on `SceneCharacterState` records what someone is wearing (was the one item 5.6 did not subsume).

### 5.5 Ownership and possession

Resolves the one-source-of-truth question left open in 5.4. **Property means title** (land,
estates, homes, accounts) and **gear means custody** (carried, wielded, worn); they are
different relations and the second cannot express the first — you do not *hold* land, you
own it.

**Evidence (measured Dec 14 on the s119 snapshot).** Ownership is already being modelled,
but only as prose: 16 ownership markers across the elements, with the ember-stone landing
in `Soren.quirks` as a full sentence ("Carries their mother's cracked grey ember-stone under
his shirt"), a stray `held item` key on `Ashen Gate`, and `properties` carrying ad-hoc
`condition`/`relation_to_academy` keys. `ElementRelationship` has no `field_options` on
`relation`, only a placeholder naming `contains`/`located_in`/`wields`/`guarded_by` — so the
LLM has no direction to put ownership in `relationships` either. This is a structuring
problem: the information exists and has no home.

**Shape.** Two `dict[str, Ownership]` fields on `Element` only, keyed by the other party's
roster name, and both declared as `relationship_format` edges so the graph, retrieval
`relevance`, `reidentify` pointer-rewrite and R10 hops work with zero Python:

```json
"owned_by": { "target_type": ["character","group"], "bidirectional": false, "relationship_definition": "Ownership", "traversal_direction": "both" },
"held_by":  { "target_type": ["character","group","element"], "bidirectional": false, "relationship_definition": "Ownership", "traversal_direction": "both" }
```

`["character","group"]` because a guild owns a keep; `held_by` adds `element` for the
container case (a scabbard, a chest of charters). `["..."]` lists and `traversal_direction`
are both already used by `CharacterMilestone` and `Element.events`, so no new machinery.

**One shared struct, one enum.** The tie's state is a single wide axis; each field draws
from one end of it, so two vocabularies in one field is not the confusion it sounds like:

```json
"Ownership": { "relation": "owned|inherited|communal|borrowed|lent|held|stolen|lost", "note": "str", "importance": "Importance" }
```

`owned_by` takes `owned/inherited/communal`; `held_by` takes `held/borrowed/lent/stolen/lost`.
The decoupled cases fall out naturally: a borrowed sword is `owned_by: {Master Vance: owned}`
plus `held_by: {Soren: borrowed}`; a found item is `held_by: {Soren: held}` with no `owned_by`
at all; an estate is `owned_by` only. The narratively load-bearing case — Soren's mother's
stone — is `owned_by: {Isolde Hakari: inherited}` + `held_by: {Soren: entrusted}`, and the
tension is the data.

**Single source of truth.** No denormalized `held_items` on Character. A convenience mirror
would be exactly the dual-source drift 5.4 warns about, and it buys nothing: the element's
own entry is where retrieval lands when the writer needs to know who has it.

**Write path.** `add_new` + `branch_update` only — no new LLM call, no third pass. The
existing example-JSON and `KEYED FIELDS` rule already cover the shape.

**Why keys, not notes.** "his mother" in a `note` string can never be resolved to
`Isolde Hakari` in the roster, so it cannot be rekeyed by `reidentify`, alias-matched, or
traversed. Every entity reference that can be a key must be a key; the whole point of this
work is to stop ownership being unstructured prose in `quirks`.

### 5.6 Conditions (status effects)

**Evidence (measured Dec 14 on the s119 snapshot).** Zero afflictions recorded anywhere, on
any subject. The gap is structural, not behavioural: `Character.status` is **6/6 locational**
("At the stone table in the Trial Ring before the Examiner…", "Standing in the Ashen Gate
intake line…"), so the one field that would naturally carry an illness or a curse is already
fully occupied by location. Nothing is written because nothing can be.

**Prerequisite.** `status` has to be vacated before conditions have anywhere to land —
5.4's code-derived `last_seen` is that step. Sequencing matters: landing `conditions` first
would give the LLM two fields and let it keep putting motion in `status`.

**Shape.** One field with a valence enum, mirroring `knows: dict[str, EpistemicStance]` —
topic key plus state, rather than two fields:

```json
"conditions": "dict[str, Condition]"
"Condition": { "valence": "affliction|boon", "kind": "str", "note": "str", "horizon": "scene|arc|open", "imposed_by": "str", "source": "stated|demonstrated|inferred" }
```

`kind` is free text with a directive placeholder, not a closed enum. The value of a
condition is in the specific one ("a curse that blinds when he lies"), and a closed enum
would collapse the interesting cases into `other`; the *valence* is the part that must be
computable, because render and `select_entries` rank a boon (something to use) differently
from an affliction (something to work around or resolve).

**Placement.** All three entity types — Character, Group and Element — per decision. A
cursed ring and a sun-faded charter are the Element cases, and they are genre-real. This
does not collide with 5.4's proposed element `condition` (intact/damaged/lost/consumed):
that is physical preservation state, this is an imposed effect.

**Levelling semantics.** `horizon: scene|arc|open` is the durability axis, matching
`Goal.horizon`. A condition that never clears is either not a condition or a character-
defining fact — the prompt should say so, and a burn-down review at scene boundaries keeps
the set from rotting into decoration. Severity is *not* a field: it is what `kind` and
`note` say, and a severity enum would invite the LLM to quantify the unquantifiable.

**Write path.** `add_new` + `branch_update` only, no new LLM call — same decision as 5.5.
**Flagged as unconfirmed:** the user ruled "no new call" for ownership in the same
conversation; it is carried here as the intended default, but conditions were not asked
about separately.

## 6. Capabilities

### 6.1 Skills and aptitudes (candidate)

Decide after the benchmark baseline, since it may not be needed. It depends on the ladders in 6.2.

The useful split is not "quantitative versus qualitative". Both kinds need quantifying at the same resolution, otherwise one stays impossible to compare. The real split is discrete versus continuous:

| Field | What it holds | Examples |
|-------|---------------|----------|
| `skills` | Discrete, named techniques used on demand, with costs and limits | "Sunbeam" pierces obsidian; "Meteor Drive" blasts through mountains |
| `attributes` | Continuous aptitudes with no activation | Raw strength; a strategist's speed or thoroughness |

Evidence: skills currently live in `attributes: list[str]` as free prose ("Engineering: proficient with improvised repairs…"), with no tier, source, limits or record of who knows about them. The list is index-addressed, so a level-up means rewriting a string, which has the churn problem in 3.2.

```
skills: dict[name, Skill]
Skill:
  can_do:        str       # 1–2 concrete sentences using the ladder's yardsticks (6.2)
  tier:          int       # rung on the magnitude ladder
  limits:        str|null  # cost, cooldown, requirements
  acquired_via:  trained | innate | item | granted
  learned_scene: str
  evidence:      event name | null   # the demonstrated feat; null = stated or inferred
  visibility:    public | secret     # links to knowledge (4.2)
  source:        stated | demonstrated | inferred

attributes: dict[name, Aptitude]       # migrate from list[str]
Aptitude:
  can_do:  str      # 1–2 concrete sentences; name the axis (speed, thoroughness, breadth)
  tier:    int      # rung on the proficiency ladder
  source:  stated | demonstrated | inferred
```

- **Progression** goes through the change log (3.1) and milestone types `feat` and `transformation` (7.1), not a separate log.
- **Migration:** convert existing `attributes` once, in code, keying on the text before the first colon.

### 6.2 Anchored scales

Problem: capability text cannot be compared across entries. One entry pierces obsidian, another outruns bullets, a third blasts mountains, and nothing orders them. In the soak, 1 of 178 element attributes contained a number and 0 of 179 element properties did. Values are ordinal words ("minimal", "low", "High-tier corporate encryption"). That is fine for a heist but would not survive a power-scaling story.

A prompt that asks for "a couple of sentences about what it can do" is a good first step, but it yields sentences measured against different yardsticks. Anchor everything to a shared, story-defined ladder. The universal Importance Scale is the precedent: it already solves comparability for importance.

| Ladder | Used by | Tier 0 |
|--------|---------|--------|
| **Magnitude** (output, durability, impact) | Skills, element durability, group force, event scale | A real-world human or object |
| **Proficiency** | Aptitudes | Real-world percentiles: competent professional, top 1%, then rungs above that defined by the story |

The low rungs are anchored to the real world, matching 4.1's "real life is the baseline." Rungs above the human range are story-specific and come from the rules harvest (first scene boundary populates, subsequent boundaries add).

```
Rung:
  tier:       int
  yardstick:  a coarse reference (a vehicle door, a building wall, a hillside, a mountain)
  exemplars:  up to 2 established feats or abilities from this story
```

- **Define the ladders once** in `rules` (domain `physics` or `technology`) or the system context. About 8–10 rungs is enough.
- **Keep the exemplars living.** The rules harvest writes the first ones at the first scene boundary, and demonstrated feats add more ("T4: Sunbeam pierces obsidian"). Anchoring to the story's own exemplars keeps the model from importing inflated genre priors.
- **Use coarse yardsticks, not invented numbers.** "Pierces a building wall" is safer than "42 cm of concrete", because false precision becomes canon in the writer's output and gets contradicted later. If the story states a number, keep it verbatim with its unit.
- **Multi-axis capabilities** (speed versus thoroughness) live in the `can_do` text, which names the axis. Add structured axes only for comparison-heavy stories.

Code validation (cheap, and aimed at power creep, the main failure mode in this genre):

- A tier can increase only on a demonstrated feat (`evidence` set).
- Cap increases at one rung per scene unless a `transformation` milestone is recorded.
- A decrease needs a stated reason (drain, sealing, injury).
- Stated claims ("the strongest in the universe") cannot raise a tier (3.2).
- Coerce unknown tiers to the nearest valid rung. Do not retry.

Check calibration before committing: ask the model to tier 10 abilities twice, and tighten the exemplars if the results are not within ±1 tier at least ~90% of the time. Also check that contest outcomes in events agree with tier ordering, flagging exceptions instead of auto-fixing them.

Where else this applies. Use it only where something will compare: a contest, a threshold or an escalation.

| Field | Apply? | Consumer |
|-------|--------|----------|
| Skills and aptitudes (6.1) | Yes | Ordering and contests |
| Element durability, capacity, security level | Yes, magnitude ladder | Threshold checks ("can this break that?") become a tier comparison |
| Group force and reach | Yes, scale enum (individual, squad, organization, city, nation, planet) | Faction-versus-faction outcomes |
| Event scale of impact | Yes, scale enum | Escalation and consistency across fights |
| Injury severity (5.4) | Yes, severity enum | Continuity across turns |
| Travel times and distances | Yes, as multiples of a real-world reference | Fast-travel stories |
| Relationship intensity | Low priority | Only if the story tracks it |
| Traits, voice, quirks, preferences, descriptions | No | Descriptive; nothing compares them |

## 7. Story structure

### 7.1 Event provenance and milestones

Evidence:

- **Milestones are never populated.** Both characters had zero at every one of the 100 turns, and the log shows no milestone-related validation failures. A type enum alone does nothing until something prompts creation.
- **Milestones cannot link to events.** `CharacterMilestone` is `{title, scenes: list[int], importance}`, while events are keyed by name. As far as I can see, nothing resolves a scene number to an event.
- **The container is a weak backstory classifier.** The prompt says `past` is BACKSTORY ONLY, yet all 28 `past` entries carry an in-story message node (for example "The Severed Security Cable"). The same occurrence is also stored across tiers: 14 of 17 `past` entries share a start node with a scene or beat, and 20 of 35 beats share one with a scene.

Put each attribute at the level where it is true by definition, and derive the rest:

| Attribute | Lives on | Why |
|-----------|----------|-----|
| `origin` (backstory, on_page, off_screen, reported) | The event | A property of the occurrence. `off_screen` and `reported` also feed epistemics |
| Milestone `type` | The event participant (`EventParticipant`) | One event can be a feat for one character, a loss for another and a revelation for a third |
| `character.milestones` | Derived view | Built in code from participants above an importance threshold |

The event's `add_new` call already emits `participants`, so a type per participant adds a few output tokens and no new call, and fixes the empty-milestones problem without a per-character call. If you prefer a stored list, give `CharacterMilestone` an `event` key and a `type` and drop `scenes: list[int]`. Characters with pre-story milestones can point at a `past` event.

Milestone types: 6–8 mutually exclusive values with a one-line decision rule each, for example `feat` (achievement through action), `setback` (loss or failure), `revelation`, `bond` / `betrayal`, `transformation` (change in identity, ability, allegiance or status) and `oath` (links to threads, 7.2). Derive revelation milestones from `knowledge` items whose `source` is learned, instead of generating the same fact twice.

Event enums:

- `outcome_status` (success, partial, failure, ongoing, unresolved) next to the free-text `outcome`. It lets code drive thread `status` and replaces part of the `outcome` rewrites, which were 24% of events updates.
- `seq`, an integer assigned in code from message-node order. Dates were `Unknown` or `N/A` in the sampled entries, so ordering is unreliable without it.

Guardrails:

- **Cross-tier dedup in code.** Reject a `past` add whose start node matches an existing scene or beat. This fixes the misclassification and saves `add_new` calls (events `add_new` was 2,673 s in the soak).
- **Validate `origin` against the node.** If a `past` event's message node falls inside the story's message range, flag or re-tag it `on_page`. First check whether `_message_node` is stamped at creation or at event start, because stamping at creation cannot distinguish a backstory event referenced at that message.

### 7.1a Tune PastEvents prompting + rename to `offscreen` (deferred)

The `PastEvents` alias was refactored from inheriting `StoryEvents` to `dict[str, StoryEvent]` with its own triggers and tightened prompts (commit `ae9f04cf`). The query prompt now asks specifically "did a character REVEAL/MENTION/REFERENCE a past event?" with concrete qualifying examples, and the creation prompt states the event happened before the story. Result: 39 in-narrative entries → 1 (a 97% reduction). The remaining 1 is a borderline case (an in-narrative "discovery" moment the model latched onto).

**Why the name `past` is wrong**: The real distinguishing axis is **what the reader witnessed**, not **when it happened on the timeline**. "Past" implies a temporal boundary (before now), which over-constrains: in stories with timeskips (e.g. The Last of Us), an event from 20 years ago is backstory to a character introduced in the present, even though it's "during the story's timeline." Late-introduced characters compound this — their backstory can overlap with earlier acts from the reader's perspective. **`offscreen`** captures the actual semantics: events the reader did not see depicted, regardless of temporal position. It also aligns with the `origin` enum value `off_screen` (7.1).

**Rename scope** (when done alongside the prompt tuning):
- Schema key: `events.past` → `events.offscreen`
- Schema definition: `PastEvents` → `OffscreenEvents`
- Format template section header
- Spreadsheet beats: `subject: "past"` → `"offscreen"`
- Any code references to `events.past`

**Prompt tuning direction**: The `origin` enum (7.1) is the proper long-term solution — `backstory` vs `on_page` vs `off_screen` vs `reported` per event, validated in code against the message node. The prompting should encode the *intent* ("this is an offscreen event the character references, not something the reader witnessed") without over-constraining the temporal boundary. The cross-tier dedup guardrail (7.1) would catch the residual edge case (an in-narrative event the model misclassifies as offscreen).

### 7.2 Threads

Threads cover promises, debts, mysteries, foreshadowing, schedules and recurring events.

**Position.** Threads are primary for narrative state (what is pending, overdue or paying off). Motivations (values, goals, fears) stay primary for character behavior. A motivation explains why a character decides something, so it belongs to the character. A thread is something the story owes the reader. It can have several participants and a lifecycle, and it can exist with no character wanting anything, such as a ticking clock.

**One home per concept.** The risk of making threads primary is double bookkeeping, so each concept has one source of truth and the rest are derived views:

| Concept | Source of truth | Role of threads |
|---------|-----------------|-----------------|
| Values, fears | Character | None |
| Personal goal | `Character.goals` (5.3) | Derived view when `horizon=arc` or `blocked_by` is set |
| Party objective | `Objective`, or a thread of kind `objective` | The thread itself |
| Promise, debt, mystery, foreshadowing, schedule | Thread | Primary |
| Held secret | Knowledge (`secret_from`, 4.2) | Derived "exposure risk" view |
| Ongoing event | Event with `status=open` | Derived view |

Some of this already exists implicitly. In the soak, 44% of applied event updates (310 of 700) were `end.*` time bumps and 24% (165) were `outcome` rewrites on events still in progress. Make it explicit.

Add to `StoryEvent`: `status` (open, resolved, dormant) and an optional `cadence` ("nightly patrol", "every third scene"). Add a thin `threads` subject only for what has no other home:

```
Thread:
  kind:               promise | debt | mystery | foreshadowing | schedule | recurring | objective
  owner:              str
  summary:            str
  due:                str | null
  cadence:            str | null
  status:             open | resolved | dormant
  source:             stated | demonstrated | inferred   # 3.2
  last_touched_scene: str
```

A read-time union in code supplies the ranked "open threads, stalest first" list, at zero extra LLM cost.

Make most of it deterministic:

- While an event is `open` and overlaps the current scene, set its `end.*` from `current_scene.now.when` in code. This removes close to half of the events patch output. Implement via the convention rule (section 2): any `TimePoint` field named `end` syncs from `current_scene.now.when` — no per-subject hardcoding. The `_message_node` stamp is the existing precedent for this pattern.
- Compute "stale" and "due" in code, and surface stale threads as reminders.
- Only creation and resolution need an LLM. They share the scene-boundary call from 4.2 ("new or resolved threads").
- An `inferred` thread cannot create an obligation (3.2), so a hallucinated thread cannot silently become something the story must resolve.

Writer-facing use: inject only the top 3–5 threads, ranked by importance and staleness plus anything due, capped at ~150 tokens. Keep character motivation in the character sections, not in the same block.

Statuses: `open | resolved | dormant` are declared by the model. Add a computed `stalled` (open and untouched for N scenes, from `last_touched_scene`), so staleness is never generated. TunnelVision's arc tracker distinguishes active, stalled, resolved and abandoned, and keeps a just-resolved arc in the prompt for a few turns so the payoff gets written. Do the same: include threads resolved within the last 2 to 3 scenes in the writer block, labelled resolved.

Arcs and objectives. This layer is missing today:

- `Arc.plot_threads` is a `list[str]` generated at arc level, and arcs were empty at turn 99, so nothing captured open threads between the scene and chapter timescales. Derive it as a roll-up of the thread subject instead of generating it separately.
- `Objective` (`{description, importance}`) stayed at its 2 seed entries for all 100 turns, yet it still runs a gate, a patch and an importance update on every scene boundary. Consider folding it into threads as `kind=objective`, with `main_objective` kept as a pointer to the top open objective. This can wait until threads exist.

## 7.5 Speculative: hierarchical format templates

The current `format_templates.json` renders all subjects as flat `Field --- value` lines with inline `<<<<<<<<<<<< path` annotations. A hierarchical Markdown format (`## Subject` → `### Sub-section` → bullets) would mirror the structure LLMs see in training data and may improve field targeting for deeply nested entries (e.g., character → relationships → person → status).

**Unproven.** No observed parsing failure motivates the change; the flat format produces correct path-patches today. The tradeoff:

- **Pro:** Hierarchical Markdown is the dominant structure in LLM training corpora. Sub-sections give the model a scanning skeleton for nested data.
- **Con:** Token overhead. Every `###` header, blank line, and bullet marker is a prefill token. At 30K context, 3–5% overhead is 900–1500 tokens per call — working against the entity-capping and description-split savings.
- **Con:** The `<<<<<<<<<<<<` path annotation contract is line-oriented. A hierarchical format requires deciding where annotations attach (header? each bullet?) and updating the parse side accordingly.

**If pursued:** scope to one subject (e.g., `general_info`) as an A/B smoke, measure patch correctness and field targeting against the flat baseline. Roll out only if quality measurably improves enough to offset the token cost.

## 8. Rollout order

0. **Record baselines** on both benchmark stories (section 9) before implementing the next item.
1. ~~**5.1** `description` split~~ **DONE** `4efa3063`.
2. ~~**3.1** Change history~~ **DONE** `78dd784b`. Per-field `{path, old, new}` on a private `_history` list, capped at 20 per path. Turn/scene/reason deferred to v2.
2a. **3.4** Rewind safety. First implement `backtrack_history` by nearest-prefix snapshot (tail swipes already work). Then add `node` and `actor` to `_history` if finer rollback is wanted.
2b. **3.3** Entity resolution. One shared resolver, then move the retriever onto it (`retrieval_plan.md` R2). Needs the Resolution probe first.
2c. **3.2 (user rung)** Stamp `user` and lock paths in code. Needed before the UI allows editing (`headless_engine_ui_plan.md` P1).
2d. **3.5** `alias_field` convention, then `reidentify` (rename + merge; schema-declared gate trigger, mechanical execution). Split (`add_new` + copy + `split_from` link) after the event-queue mechanism in `architecture_notes.md`. The minting gate — its precondition — shipped first (`e2bc4d0c`); the partial-name residue it cannot close is the merge case that motivates `reidentify`.
2f. **3.6** Entity minting. Measure the current model first (one run, the s605/s623/s624 classification method); only build if junk share or cross-subject duplication fails that measurement. If it passes, this stays unimplemented and the closed-evidence note in 3.6 is the record.
2e. **Nothing.** Guide-side note planting was the open item and is closed: prompt-channel work
    (to-plant tier, unbounded outstanding tier, plan-view delivery of `recalled`) was each tested and
    none moved planting — detail and measurement in `architecture_notes.md` §6. The residual is the
    guide's spontaneous prose, same class as writer echo; the instruction-strength lever is the only
    thing that has ever moved it, and it lives on the writer side.
3. **4.1** Rules harvest. **PARTIAL** — trigger + `dict[str, WorldRule]` shape done. Remaining: deviation framing in prompt, scoped patches, regex-gated harvest (step 7).
4. **7.2** Deterministic parts (`end.*` from `current_scene`, stale and due computation).
5. **5.4** Code-derived `last_seen`.
5a. **5.5** `owned_by`/`held_by` on Element. Independent of everything else; schema-only,
    then the two prompt templates. No Python.
5b. **5.6** `conditions` on Character/Group/Element. Blocked behind 5a's ordering only in the
    sense that both land in the same templates — and behind 5.4, because `status` has to be
    empty of location before an illness has a home.
6. **7.1** Guardrails (cross-tier dedup, `origin` validation). Deterministic and independent of the rest.
7. **4.1** Scoped patches and regex-gated harvest, replacing the `general_info` rewrite.
8b. **4.4** `plans` map: add the branch beside `entries`, migrate existing `type: plan` items, then re-soak the plan probes.
8c. **4.5** Path-bound knowledge items: only after 2d (`reidentify`) and the minting gate exist; `list[str]` exact paths, wildcards deferred to a validator stage.
8d. **4.6** In-world lexicon: replay probe first (4.6), then the shared `TermDef` field on `Element`, `Group`, `Character` and `WorldRule` with the inline render, then the aggregated glossary block. "seen fire" goes first — five knowledge entries collapse into one rule.
9. **7.1** Milestone types and enums, once milestones are actually being populated.
11. **3.2** Precedence rule, then `source` on goals, threads, rules and character and group relationships, after knowledge and values exist.
12. **7.2** Roll-up of arc `plot_threads` from threads, once threads exist and arcs close during a run.
13. **6** Skills, aptitudes and ladders. **PARTIAL** — schema rework done (attributes/skills as keyed dicts with `can_do`, `tier`, `source`) and both ladders render (`capability_ladders` block in `format_templates.json`). Remaining: code validation, migration of old `list[str]` data.
14. **11** Unbounded fields: 11.1 decay traversal fixes (prerequisite) → 11.2 branch-update deletion → 11.3 knowledge selection → 11.4 identity merge → 11.5 context budget (last resort).

**5.2 / 5.3 / 4.3 — DONE, validated s594–s610.** Values and goals populate for every character (16/16 by s610), sources mix stated/demonstrated/inferred with behavior-derived maxims, and the `plan` KnowledgeItem type rides the existing knowledge trigger (0 entries early is expected — plans need multi-character machination to observe). Both render in the writer context; 4.2's per-stance `knows` lines shipped flat as designed.

## 9. Measurement

The soak already has needle probes (for example `n01`…). Add one probe family per item:

| Probe | Section | Pass criterion |
|-------|---------|----------------|
| Drift | 5.1 | `description` size and item count per character stay roughly flat over 100 turns |
| Leak | 4.2 | A planted fact with `secret_from: X` never appears in X's replies |
| Thread | 7.2 | A planted promise or schedule resurfaces when due or stale. Every open event, objective and arc-horizon goal appears in the derived list exactly once |
| Provenance | 7.1 | Zero `past` entries with in-story nodes. Zero events duplicated across tiers |
| Value | 5.2 | Replies follow the stated tension in a planted dilemma. Value edits stay near zero per 100 turns outside trigger milestones |
| Source | 3.2 | No `inferred` item is asserted as canon. No `inferred` patch overwrites an `observed` value |
| Rule | 4.1 | 20–30 deviation rules after the rules harvest populates them. No `meta` rule asserted as a world fact. A rule stated once in-story is harvested within N scenes |
| Skill | 6.1 | A planted technique and tier-up are recorded in history, with no silent downgrade. A stated claim does not raise a tier |
| Ladder | 6.2 | Two-pass agreement within ±1 tier at least ~90% of the time. Contest outcomes consistent with tier ordering. Tier-increase rate per character |
| Resolution | 3.3 | No mention in a gold set (`The Vault`, short names, titles, nicknames, names with punctuation) resolves to the wrong entity. Zero `re.error` from entity names. |
| Retrieval | 3.3, `retrieval_plan.md` R0 | Replay only, no LLM calls. Planted facts appear in the injected context (recall@k). Report the share of injected tokens that duplicate the live window and the false-seed rate. A beat served at consecutive checkpoints with no new mentions is not re-served. |
| Knowledge render | 4.2 | For each scene, an item whose edges exclude a scene character renders that character as `unaware`. No item without an edge to the scene cast renders unfiltered. |
| Rewind | 3.4 | Swipe, edit or delete at turn N: state equals the pre-N state (fields, new entries, history). `user`-stamped edits are untouched and reported. |
| User edit | 3.2 | No LLM patch overwrites a `user`-stamped path, and the attempt is logged. |
| Cost guard | all | Per-scene-turn calls and tokens do not rise after an addition. If they do, it is wrong-shaped |
| Echo | 3.5, `writer_replay.py`, `--spoof-turn` | Replay a captured writer request with the variant; n>=5 per arm, **same server session**, control included. Score needles by term families, not literal spans — literal matching has produced two false negatives |
| Context use | writer prompt | Deterministic `ctx a/b` per turn plus judged `missed` / `appropriately_omitted` / `used_in_paraphrase`. **`missed` is the metric that must move** in any writer-side change; the raw rate is a denominator effect |
| Minting | 3.5 | Post-cast junk share (unnamed presences, descriptive clauses, crowds, article and partial-name duplicates) per 25 turns; zero placeholder or duplicate-title archive keys |
| Planting | — | Distinct planted notes / scheduled notes in the same turn range, attributed by source tier. Closed as a prompt-channel dead end: the guide plants ~4 of 19, from its own spontaneous prose (setting-derived needles), not from any offered tier |
| Prefix freeze | `performance_optimization.md` 7 | `measure_scene_split.py` on the real writer requests: `Start:` in head, `Now:` absent from it and last in history; within-scene heads byte-identical in the freeze arm and never in the control; head divergence confined to the Scene Focus / Current Scene tail. Do not measure this from `context.txt` — that grows by B/C and reads as churn |

### Benchmark stories

Keep the heist as the performance and regression baseline, since it is already measured. Add a second, deliberately different story for what the heist cannot cover. An original shounen or manhwa-style story is a good fit:

| Coverage gap in the heist run | What the second story exercises |
|-------------------------------|---------------------------------|
| 2 characters; `select_entries_min_size` is 4, so character selection never ran | A large, growing cast: selection, roster compaction, knowledge fan-out |
| Rules stayed at 3 seed entries | A power system with real deviations from baseline (4.1) |
| 1–2 chapters, empty arcs | Sagas: arc and chapter roll-ups (7.2) |
| Few long-running commitments | Tournaments, rivalries, training, prophecies: scheduled and recurring threads |
| One character hiding something | Hidden power levels and secret identities (4.2) |
| Skills as prose in `attributes` | Learned techniques, tier-ups and comparable capabilities (6) |
| Mostly continuous time | Time skips and travel between realms (5.4) |

Design notes:

- **Use original characters and an invented power system.** A famous canon lets the model fill gaps from pretraining, so memory failures pass probes for the wrong reason.
- **Script planted facts and score recall.** Keep a gold list per item: who knows a secret, a promise with a due scene, a technique learned at a known turn, a rule stated once. The harness already has an auditor and beat tracking to extend.
- **Replay for state quality, run live for writer behavior.** Record the transcript once and replay it through DSS only, so every build sees identical input. Otherwise each item changes the story itself, since the writer reads DSS state. Use live runs only for probes that depend on the writer, such as leaks.
- **Control noise.** Local calls run at temperature 1.0, so use at least 2 seeds for headline metrics or lower the DSS temperature. Compare call and token counts across builds. Wall-clock time is confounded by server stalls (turn 38 of the soak had 50–142 s TTFT stalls).
- **Reach arc level.** Set the cadence so at least one arc closes within the run, otherwise the 7.2 roll-up is untested.
- **Shorten the loop.** A full 100-turn run took about 10 hours. Use targeted replays between items and one full run per milestone.
- **Retrieval needs no LLM at all.** Replay the recorded transcript and state snapshots through the retriever only, so a retrieval change is checked in minutes (`retrieval_plan.md` R0).

Expect this genre to stress `status` over `description` (power-ups and injuries are short-lived) and the change log, which also makes it a good check on 5.1.

## 10. Open questions

Entity references (deferred):

- The LLM sometimes paraphrases entity names (e.g. writing "a location in the building" instead of the slug `conduit_junction`) when populating cross-reference fields (`knows`, `relationships`, `learned`, `participants`). Two complementary mitigations considered:
  - **Prompt-side:** a `_references: "<subject>"` convention in schema defaults that generates a comment hint ("Keys must be exact slugs from the <subject> subject") in the example JSON. Low effort — effectively a template wording change. Can be done incrementally per field as the need arises.
  - **Validation-side:** post-apply set-membership check. For a field with `_references: "knowledge"`, validate that every key (dict field) or element (list field) exists in `keys(data["knowledge"])`. Type-aware: dict → validate keys, list → validate elements. CurrentScene should be excluded (it legitimately references unidentified entities before they're added to their subjects). More complex — needs the data tree at validation time and per-type logic.
  - **Shared resolver (3.3):** both mitigations can reuse one resolver. `_resolve_dict_key` and `_retarget_dict_key` already handle lookalike spellings, but no string matching fixes a paraphrase such as "a location in the building", so keep the validation-side check for those.

Data model:

- Should `knowledge` be a shared subject or live on each entity? The plan assumes shared with derived views.
- Should characters and elements get a declared `aliases` field, or keep deriving aliases from relationship entries (3.3)?
- Should milestones stay a stored list or become a derived view over event participants? The derived view needs no per-character call but needs backstory events for pre-story milestones.
- Should threads and events merge long-term? Keep them separate until the overlap proves too large. Should `Objective` fold into threads or stay as the structured form of `main_objective`?
- Should rule `scope` be free text or a reference to a location or group entry? References are validatable but couple rules to the entity subjects.
- Should the ladders live in `rules` (assumed) or their own small subject? Is `yardstick` free text or a fixed list of reference objects (easier to validate, less flexible)? Should a power-scaled flag set at creation avoid carrying the ladders in a heist or slice-of-life story?
- How should existing `attributes: list[str]` data migrate to a keyed structure? Keying on the text before the first colon works for the sample data, but other stories may not follow that pattern.
- How much change history per field before compaction? Start at 20 entries and tune.

To verify in code:

- After `backtrack_history` restores the nearest earlier snapshot (3.4), how are the turns between that snapshot and the current history handled: replay through DSS at full cost, or accept the gap? Where is `delete_message_chunks` called from, if anywhere?
- Confirmed: `_safe_subject` hides failures from `_get_relevant_elements` and `_get_relevant_groups` (3.3). Should it surface a visible warning in the UI and the soak log?
- How much of `last_x_messages` and the rolling summaries overlaps the RAG-selected messages (`retrieval_plan.md` R3)?
- Is `_message_node` stamped when an event is created or when its `start` is recorded? The `origin` validation depends on it.
- Which `GeneralInfo` trigger is intended: the run's `on_new_scene` patch plus rewrite, or the repo example's `always` patch only?
- Which prompt produced the 3 seed rules, given that `initial_population` mentions only `writing_style`, `tone` and `themes`?

Scope decisions that need data first:

- Should `source` apply to group `purpose` and `culture`? These are often inferred from few observations, but a per-field source adds a sibling field for scalars. An entry-level marker, or routing group facts through `knowledge`, may be cleaner.
- Do character and group relationships need `source`? The soak has too few updates (34 on two characters) to measure. Decide once the change log provides data.
- Should element relationships be tracked at all, or restricted to important elements? The soak shows 260 updates and 22% revisited paths for the lowest-value relationship type.

## 11. Unbounded fields, pruning and relevance

**Status: BUILT (branch `feat/unbounded-fields`, awaiting soak validation).** 11.1–11.5 landed as six
commits: decay traversal fixes + convergence no-demote, entry removal with dual-format parsing (null delete
and RFC 6902 `remove`), knowledge selection by decayed relevance (schema threshold 75, strict relationship
filter, `_stance` line), reidentify folding a duplicate entry key, and the config-gated context budget
(`context_budget_chars`, default 0 = off). Hermetic checks: `selftest_graph_traversal.py`,
`selftest_branch_removal.py`, `selftest_knowledge_selection.py`, `selftest_reidentify_merge.py`,
`selftest_context_budget.py`.

Follow-ups from the s150/s151 smoke loop, same branch: the PRUNING clause no longer names `knows` (framing
it as delete-only stopped the model writing `knows` edges — s150 lost all of them) and the relevance filter
fails open when a subject has no signal; message summaries are one pronoun-free line (s151's 45 KB rolling
summaries came from the model inventing `**Event:**`/`**Key developments:**` layouts); `retrieval.recent` is
per archive bucket (scenes 3, chapters 2) and the `arcs` archive subject declares `recent: 2`, with the
chapters bucket rendered only by its own section; populated/crystallized entries share one canonical key;
entry-path validation resolves alias-declared containers (Knowledge `entries`), rejects a scalar written to
a struct entry, and no longer pops a nested container on null. Tests: `selftest_recent_events.py`,
`selftest_message_summary_prompt.py`, `selftest_population_keys.py`, `selftest_branch_removal.py`.

Then, from the s153 soak: 11.6.1's write-side guard (`e6ab003d` — a relationship map is written one referent at
a time, never wholesale) and 11.6.2 + 11.6.3 (`36afa808` — minted names reach the following prompts).

Fields that grow without bound (knowledge, conditions, goals, `held_by`) are managed by the LLM through the
branch-update prompts, not by a programmatic lifecycle: the prompt tells the model to delete what resolved,
and the write path has to accept that. Three pieces: LLM-driven deletion (11.2), decayed-relevance selection
for knowledge (11.3), and identity merging (11.4). The relevance scorer has to be fixed before anything is
built on it (11.1), and a context budget stays as a last resort (11.5).

Measured: s149 turn_018 (19 turns) — knowledge 60 entries, conditions 81, goals 13; s145 turn_61/100 —
conditions 142, goals 59.

### 11.1 Decay traversal fixes (prerequisite)

`traverse_graph_detailed` (`rag/structured_rag/entity_graph_query.py:667`) has two defects and an order
dependency. All three were measured on the s149 `turn_018` snapshot:

- **Last-entry-only (713-725).** `for nbr in neighbors:` is dedented out of `for entry in entries:`, so only
  the last entry of a field's target list is traversed. Kira's two `character→character` edges (`The Examiner`
  @35, `The Annex caretaker` @55) are never reached — `relationships` is `[character, element]` and only
  `element` is walked; `character.milestones` walks only `arc` (offscreen/beat/scene/chapter dropped);
  `group.owned_by` dropped.
- **Path chaining (748-780).** A node that already has a path record never records its own direct edge
  (`if previous_paths:` builds only combined paths). A seed reached from another seed has its outgoing edges
  gated by the incoming edge: group @50 → character → knowledge = `50 * 0.5^0.4 = 37.9` instead of 75. With
  the group seed, Kira's record holds 19 paths, all from the group.
- **Order dependence (699).** `list(relevant.keys())` order comes from a string set (hash-randomized per
  process); with chaining, which node is expanded first decides the score. Same graph and seeds, four
  `PYTHONHASHSEED` values: `knowledge` 20 / 3 / 20 / 3, `element` 1 / 0 / 1 / 0. The relevance set is not
  reproducible across processes.

Fix (validated in simulation — all four hash seeds give `character 4, element 1, group 3, knowledge 20`):
move the `for nbr in neighbors:` block inside `for entry in entries:`, always record the direct 1-hop path
alongside combined paths, iterate types/names/neighbors in sorted order.

**Convergence policy.** `_apply_convergence` (`retriever_relevance.py:565-602`) averages source relevance
across every vouching source, so one weak co-vouch drags a direct seed edge under `final_threshold` (75).
Under a fixed hash seed: default `knowledge 20, character 4` vs `convergence_enabled=False` `knowledge 37,
character 6`. All 69 `knows` edges carry importance 75, and 16 of the 40 dropped knowledge entries are known
by a scene character. Two edits: (a) at 566-569 `source_relevance` takes `max(rel, init_rel.get(id, 0.0))`
(using the seed map built at 550-553) so a seed's own relevance is its seed relevance (75), not its best
inbound path (50 from a group edge); (b) at 601 `relevance = max(base_rel, base_rel + (pull_target - base_rel)
* pull_strength)` so convergence never demotes. Convergence stays a consensus boost.

### 11.2 Branch-update deletion

The templates already say `DELETE the entry (emit a change setting the key's value to null)`, but
`_validate_branch_updates` Layer 5 (`agents/data_summarizer/updates.py:643-651`) rejects it
(`null is not a valid value for an entry`) and `_apply_validated_updates` has no delete branch. s149
(19 turns) logged 221 rejections: `current_state.conditions` 172, `goals` 30, `held_by` 16, `knows` 2,
`setpieces` 1 — every prune attempt is an error plus a retry.

- Layer 5 accepts `null` on an entry-targeted path (a key inside a `dict[str, Struct]` or a list index) and
  converts it to a removal; `_apply_validated_updates` gains the delete branch (dict key pop, list index
  drop), skips `_`-private keys, logs every removal. Guards: entry-targeted paths only (never a struct field,
  never the container); per-turn removal cap.
- **Dual-parse:** the response parser also accepts RFC 6902 ops (`{"op": "add|replace|remove", "path": "/a/b"}`)
  and converts pointer paths to the internal `{path, value}`/`keyList` form; `remove` maps to the same delete
  path as `null`. Templates stay on `path`/`value` for now.
- A/B (`benchmarks/jsonpatch_ab.py`, local model, captured s149 prompts): 9 prompts across subjects — arm A
  (`path`/`value`) 8/9 json-ok, arm B (RFC 6902) 8/9, same failures (one `\'` escape); 8 delete-warranted
  prompts — arm A 23 `"value": null` vs arm B 20 `{"op": "remove"}`, both 8/8 shape-ok, 0 scope violations.
  RFC 6902 buys a schema-valid delete representation, not better compliance.

### 11.3 Knowledge selection by decayed relevance

s149 `turn_018`: 60 knowledge entries; `relevant_entities["knowledge"]` at `final_threshold` 75 keeps 20
(33%). The other 40 have no `knows` path from the scene cast (24) or only weak paths (16 — the convergence
effect in 11.1). The graph half of 4.2 is closed (PR #12: knowledge in the graph, 69 `knows` edges at
importance 75); what remains is consumption.

- Knowledge is not a cast subject: it flows through the passthrough loop in `_assemble_subjects`
  (`context_retriever.py:715-726`), which copies the whole subject and ignores `cap`/`importance_threshold`.
  The passthrough must honour `importance_threshold`; no cap for knowledge (decided).
- **Strict relationship filter:** a relationship target must be in the selected/rendered set for its subject —
  `knows: foo` never renders unless `foo` is in the rendered knowledge block. One place: the graph field
  enrichment requires the target to be in the selected set of the subject that owns its entity type (resolve
  via `key_for_entity_type`).
- Render the per-stance line 4.2 specifies (`knows: A, B | suspects: C | unaware: D`), computed in code.

### 11.4 Identity merge

`_execute_mint_reidentify` (`agents/data_summarizer/discovery.py:140-148`): when `new_name in data`, it calls
`_apply_reidentify(canonical=old_key)`, which takes `_execute_merge`'s alias-only branch
(`reidentify.py:212-223`) and returns without deleting the duplicate key. s149: three merges logged at
23:50:57 (`Orrel Vance`, `the man beside it`, `the Annex caretaker (Orrel Vance)` → alias of
`the Annex caretaker`), and turn_019-022 still carries all four keys.

- When the merged name is itself an existing entry key, fold it in: union aliases, keep the higher
  importance, keep non-empty fields, rewrite references (`_rewrite_entity_references`), delete the duplicate
  key. Same for the `canonical in data` branch of `_execute_merge` (currently re-keys to `canonical (2)`).
- No deterministic alias↔key merge: two individuals can share a persona alias.
- `add_new` query template: a different individual who shares a title or alias answers `add_new`, not
  `reidentify`.

### 11.5 Context budget (last resort)

Standing rule: under 40K tokens whenever possible; the rig tolerates >60K. s149 turn_018 renders 172 KB
(~45K tokens) at the writer call; s142 turn_100 250 KB (~66K).

- `trim_to_budget()` on `RetrievalContext` after `_assemble_subjects`, before render: drop the
  lowest-relevance entry from the largest subject (relevance = decayed unified score, own importance as
  tiebreak; never drop scene-cast anchors or `current_scene`), log every drop with its score. Config-gated
  (`context_budget_chars`), default off until measured.

### 11.6 Referent supply: keeping relationship targets resolvable

Background: `knows` on a Character is `dict[str, EpistemicStance]` keyed by a knowledge entry slug, and the
model has to reproduce that slug from memory. s153 measurement (run `shounen_adventure__be24c64b`, turn 16,
38 real knowledge keys, only 2 rendered into the Character prompt):

| category | count |
| --- | --- |
| `knows` target minted in an **earlier** turn | 0 |
| `knows` target minted in the **same** turn | 0 |
| `knows` target **never minted** (fabricated) | 9 |

Resolvable `knows` edge rate across seeds: s151 7/28 (25%), s152 12/24 (50%), s153 3/8 (38%). Wipe rate for
whole-map writes: s151 6/10, s152 1/1, s153 2/5.

The fabricated slugs are **near-misses of real keys**, which is the signature of paraphrasing a half-remembered
key rather than inventing one:

```
maze_smoke_signs              -> smoke_in_maze, someone_ahead_in_maze
bran_gale_lit_applicant       -> bran_gale_lit_ember
bran_gale_hiding_in_maze      -> bran_gale_long_term_occupant_of_maze
hakari_twins_share_perception -> twins_keep_shared_perception_secret_from_outsiders
sweeper_holds_no_ember        -> sweeper_stopped_at_door
```

Conversely, when the keys *were* in view the model wrote correct ones: at 21:22:21 the fire-maker's whole-map
write (rejected by the 20-removal cap) carried `hakari_twins_unlit` and `hakari_twins_from_sedge_isle`, both
real. So the binding constraint is **key access**, not fabrication propensity.

**What the model can already see (measured, not assumed).** The `knows` field is *not* invisible: the entry-level
`Character.branch_update_prompt_template` renders, for every call,

| channel | carries `knows` | content |
| --- | --- | --- |
| `{{ example_json }}` (3,110 chars) | yes | `"knows": {"knows_key_example": "suspects"}` |
| `ENUM CONSTRAINTS` | yes | `knows.*: knows \| believes \| suspects \| spreading \| sees_through` |
| `Relevant Schema` | pointer | `#!/definitions/{{ schema_class }}` into the full schema in `context.txt` (26,631 chars for `Characters`, carrying the full `knows` block and its description) |

So the field, its shape, and the stance enum are all present. What is missing is only the **set of legal target
keys** — and the example's placeholder key teaches the opposite lesson, that an arbitrary key name is acceptable.
That is the entire defect, and it is narrower than "`knows` is unreachable".

Cost note on where these blocks live: `example_json` / `schema_snippet` / `enum_constraints` are **prompt**
template content (per-entity-type, ephemeral per subject pass), not **format** template content. Only format
templates are prefix-cached, and only those entries declaring `"placement": "inline"` + `"stability": "turn"`
opt out (today: `current_scene_now` and the three `entity_current_state` entries). A target-key list injected
beside `enum_constraints` therefore costs nothing in the cached head; it repeats across the per-entry prompts of
one subject pass, where it is stable and cacheable for that burst.

The format side supplies no vocabulary to fall back on either: at turn 16 the `### Knowledge` block renders a
single entry (263 chars) because the 11.3 relevance filter kept 1 of 38 (`knowledge retrieved: 1 entries` for
turns 10-20). The full key list at that size is 746 chars ≈ 186 tok — noise against a 65K context, and the
cheapest possible fix for the near-miss pattern.

Ordering is a **cycle**, not a chain — so no single reorder solves it:

- `Character.knows` → `knowledge` (characters need knowledge first)
- `StoryEvent.participants` → `character`; `Element.held_by` → `character`, `group`, `element` (events/elements
  need characters first)

Current processing order is the `subjects` map insertion order, which matches the log exactly
(`characters groups elements current_scene events general_info arcs knowledge`). The schema `order` trait does
**not** drive processing — `SUBJECTS.ordered()` has one consumer, `context_engine.py:1067` (retrieval). A
reorder is therefore a map reorder, not an engine change, but it also changes retrieval order (`ordered()` is
positional) and needs a snapshot parity check.

Stages, cheapest first. Each has a measurable outcome in the next soak (phantom `knows` rate, empty-wipe count,
`relevant_entities['knowledge']` resolvability).

**11.6.1 Enforce referents (validation) — `knows_dynamic_options`.** BUILT (`4935b0d0`, with 11.6.6). The check
side, not the supply side. Declared as `relationship_format.<field>.dynamic_options: true` (Character/Group
`knows`); the resolver lives in `utils/subject_names.py` (`dynamic_option_fields`, `referent_subject_keys`,
`live_referent_keys`, `nearest_referents`) and is shared with 11.6.6. Layer 4c in
`_validate_branch_updates`; `tests/selftest_referent_validation.py` (29 checks). Schema-defined, mirroring
`field_options`:

- A relationship field declares `"<field>_dynamic_options": true` (e.g. `Character.defaults.knows_dynamic_options`)
  or, more generally, a `"dynamic_options"` block naming the target subject. The engine resolves the target
  subject from `relationship_format.<field>.target_type` (already declared: `knows` → `knowledge`,
  `relationships` → `character`, `group_status` → `group`, `milestones` → `[offscreen, beat, scene, chapter,
  arc]`, `held_by` → `[character, group, element]`, `participants` → `character`).
- The declaration is **static policy only** — it names the rule, not the values. Schema itself stays identical
  turn to turn (the resolution is a `$data`-style pointer: "the keys of subject X", expressed as the trait). The
  resolved list is injected at the **prompt** slot, exactly like `enum_constraints`, so the declaration never
  grows and never enters a cached block.
- At validate time, a relationship **key** (not a value) must fuzzy-match a live entry key in the target
  subject; the retry feedback names the nearest candidates (the same shape as Layer 5's messages). This is the
  structural twin of `_prune_dangling_targets`, which already resolves `target_type` → subject key at render
  time — the validation layer gets the inverted lookup.
- Must account for keys added **this turn**: consult the turn ledger (11.6.3) for the target subject in addition
  to the on-disk entries, so a referent minted 3 s earlier is legal.
- Open question: fuzzy threshold. Near-miss rate above suggests a token-overlap or edit-distance floor rather
  than exact match; the retry message can carry the 3 nearest keys, which doubles as a bounded vocabulary drip.
- s160 measurement (23 turns, broaden to every relationship field): 43 of 55 referent rejection lines were
  **normalized-equal** to a live key (`The Examiners chalk slate` → `The Examiner's chalk slate`, `The Twins
  Arrival at the Ashen Gate` → `The Twins' Arrival at the Ashen Gate`, `Examiner` → `the Examiner`) — the
  model does not reproduce apostrophes even when the error prints the correct key, and the retry repeats the
  same rejection 3× → the update is dropped (`No valid updates` ×15, e.g. `elements.entries.The copper
  wrist-cords`). Fix direction: accept a referent whose `_normalize_entry_name` form matches exactly one live
  key and **canonicalize the path key to that live key**; keep the nearest-keys rejection for the rest
  (9/55 phantom, 3/55 wrong subject type). **IMPLEMENTED (4935b0d0):**
  `parsing.resolve_live_referent` (exact → unique normalized match → ambiguous list); Layer 4c canonicalizes
  `keyList[1]` + the display path and logs `Canonicalizing relationship key:`; 2+ matches stay a rejection
  naming the candidates; a key owned by another subject is named by its entity type
  (`is a group entry, not a characters entry`) via `SubjectRegistry.bucket_entity_types` +
  `_referent_other_owners` (schema-derived, no subject names). `selftest_referent_validation.py` 53 → 68 checks.
- s160 measurement (retry semantics): the retry loop (`updates.py:995-1036`) regenerates the whole list and
  discards the previous attempt's `valid_updates`. Kira Hakari 21:49:40 wrote 6 `knows.*` (5 valid + 1
  phantom); validation rejected only the phantom, the retry returned a smaller list with **none** of the 5
  valid knows — the run ends with 2 knows total (s159: 41). Fix direction: keep the valid subset from every
  attempt (merge across attempts by path, last attempt wins) or apply attempt 1's valid subset and re-ask
  only for the rejected paths. **IMPLEMENTED (4935b0d0):** valid updates are unioned by
  canonical `keyList` across attempts (a later attempt overrides only the paths it re-sends; a removal on a
  path overrides an earlier write on the same path), and the retry feedback asks for the **complete** list
  instead of "corrected paths only". New `tests/selftest_branch_update_retry.py` (12 checks, red vs pre-fix).

**Validator set ≠ prompt set — deliberately.** These must not share one accessor verbatim. The validator checks
**existence against all live keys** (plus this turn's mints); the prompt shows a **useful subset** (11.6.6).
Collapsing them breaks either way: validating against the prompt's own relevance-filtered subset would reject a
reference to a real-but-unRendered fact — and at turn 16 that subset is 1 of 38, so 37 real facts would become
illegal targets. Validating against truth and showing a subset accepts the correct-but-unprompted reference and
still conveys the vocabulary that prevents near-misses.

**11.6.2 Intra-subject aggregation (no reorder, no plumbing).** BUILT (`36afa808`). `add_new` already runs ~3 s
before the first per-entry prompt inside the same subject pass (s153: `add_new` 21:03:11.531 → `Character` prompt
21:03:14.672), and `_new_entry_names` is already populated and passed into every `DataTurn`. It is currently
consumed only by the traversal whitelist (`traversal.py:219`). Exposed as `new_entries` in `format_kwargs`,
rendered as one line (`New entries added this turn: name_a, name_b`) in the four entry-level
`branch_update_prompt_template`s (Character/Group/Element/Knowledge), placed before `Entry to review` and
collapsed to nothing when the set is empty. Each subject renders its **own** role of the ledger, so a
cross-subject section is marked tentative.

**11.6.3 Cross-subject provisional ledger.** BUILT (`36afa808`). After each subject's `add_new`, the minted names
are recorded in a **turn-level** ledger (`DataTurn.turn_new_entries`) keyed by subject; every later prompt
renders `New entries in knowledge this turn (tentative): ...`. Order-dependent (only earlier subjects appear) but
costs zero extra LLM calls. The turn scope matters: `_new_entry_names.clear()` fires per subject
(`generate()`, core.py), so the ledger deliberately survives it and clears only at the turn boundary. Capped at
40 names with `... (N more)`. Fed at both mint sites in `discovery.py` and drained at the rejected-mint discard
in `reidentify.py`. `tests/selftest_new_entry_ledger.py`.

**11.6.4 Aggregate minting first pass.** Run only the `add_new` triggers for all subjects, ledger the names,
then run the normal per-subject pass with the full ledger. Removes the order dependence entirely; costs a second
trigger pass and needs a definition of a "provisional/tentative" entry (today `add_new` is what writes the
entry, so a mint pass would have to stop short of population).

**11.6.5 Reorder.** `knowledge` → position 1 in the `subjects` map, matching Knowledge → Events → Characters →
Groups. Only worth doing after 11.6.3/11.6.4 measurement, and it cannot be the whole answer because of the
cycle. Also flips retrieval order.

**11.6.6 Bounded target-key list (supply).** BUILT (`4935b0d0`, with 11.6.1). `{{ dynamic_options }}` in the
Character/Group branch-update template renders `REFERENT KEYS — a relationship key MUST be one of these live
entries ...` from the shared resolver (live + this turn's mints, capped at 60 with `... (N more)`, relevant keys
first past the cap); the example key is now `<existing_knowledge_key>` instead of `knows_key_example`. Render
the declared target keys per relationship field, filtered
and capped — graph-relevance first, recency as tiebreak, same shape as the element cap. Full list while it is
cheap, relevance-gated only when it binds:

| subject | keys (s149/s153) | full list cost |
| --- | --- | --- |
| characters | ≤ 8 | negligible |
| groups | ~5 | negligible |
| arcs | ~1 | negligible |
| knowledge | 24 @ turn 11, 38 @ turn 16 | 746 chars ≈ 186 tok |

So the break-even is far out: at ~800 knowledge keys (turn ~300 extrapolation) the full list is ~6K tok and the
11.3 relevance gate has to take over. This is the only stage that attacks the near-miss pattern directly and
does not depend on ordering.

Because the rendered list is only a hint, it must never be the ceiling: a reference to a real entry outside the
rendered subset is legal (see the validator/prompt split in 11.6.1). Supplying the subset reduces near-misses;
the validator enforces existence. Those are two different jobs and both are needed.

Also fix the placeholder while here: `"knows_key_example"` in the `example_json` for Character/Group teaches
that an arbitrary key name is acceptable — the one line in the prompt that actively contradicts 11.6.6.

Implementation note: 11.6.1 and 11.6.6 share a **resolver** (target subject from `target_type`, live keys
including this turn's mints), not a **set**: the validator takes the whole live key set, the prompt takes the
filtered/capped subset. Sharing the set would either hide legal targets from the validator or dump 6K tok into
an 8-prompt-per-turn burst.

**Broadened to every map-typed relationship field (`4935b0d0`).** s159 measured dangling edges across every
declared relationship field on the final snapshot — `knows` (the only field carrying the trait) was the one with
zero: events.learned 45/86, elements.relationships 24, elements.events 20, events.participants 13,
groups.characters 6, elements.held_by/owned_by 3, characters.relationships 1. The trait now sits on Character
`relationships`/`group_status`/`knows`, Group `relationships`/`characters`/`knows`, Element
`relationships`/`owned_by`/`held_by`/`events`, StoryEvent `participants`/`setpieces`/`learned`. A list-typed
field (`Character.milestones`) is excluded by construction: `dynamic_option_fields` returns mapping fields only
(their keys are referents; list indices are not). The resolver resolves archive-bucket targets (`scene` →
`(events, scenes)`, `chapter`, `beat`, `offscreen`) so event names and `elements.events` validate against the
real buckets, and the example placeholder names every target (`<existing_character|group|element_key>`).
`{{ dynamic_options }}` landed in the Element and the three events bucket templates as well. Block sizes on the
s159 final snapshot (86 knowledge keys, 60 shown): Character 3.9K chars, Group 2.3K, Element 2.9K, StoryEvent
2.4K — prompt-side and ephemeral. `tests/selftest_referent_validation.py` 29 → 53 checks.

**Self-alias guard (`4935b0d0`).** An alias equal to the entry's own key resolves to nothing, and the model's
alias rewrite after a re-key overwrote the alias reidentify had just recorded (`Cald.aliases == ['Cald']`, the
old key lost — s159 17:44–17:45). A branch-update alias write whose value normalizes to the owning entry's
key is ignored at validation (silent, no retry); the hygiene pass strips stored self-aliases (`self_aliases_removed`
in the stats) as the durable cleanup. `tests/selftest_self_alias.py` (11 checks).

**Container shape: the `-` append token only applies to a list (`6d6a6da0`, plus the generated
`FIELD PATHS` block).** s164: 20 of 41 referent rejections were `-` used as a map key (`events.-` 11,
`learned.-` 4, `setpieces.-` 3, `relationships.-` 2), 5 branches dropped after the retry gave up, and one
`traits.-` write was **accepted**, storing a literal `-` key on `elements.entries.The Ninefold Trial` that
persisted turns 10→19. Three causes, three fixes:

- The static prose taught `traits.0` / `traits.-` as the list form, but `traits` is `dict[str, str]` in both
  classes that declare it — the prompt's only worked example of `-` was a map field, and KEYED FIELDS names
  `traits` and `events` together, which is how the example transferred. Examples are now generic
  (`list_field`, `map_field.<key>`); PATH TYPES states that a map key is a name and never `-` or an index;
  the per-class expected-output blocks were corrected (`tests/selftest_prompt_example_paths.py` resolves every
  example path against its own class schema).
- `SchemaParser.get_field_path_forms` walks the class (the same JSON-schema walk as `get_enum_constraints`) and
  `{{ field_types }}` renders a compact `FIELD PATHS` block in every branch-update prompt — one line per
  container/object field of *that* class (`traits: map -> traits.<key>`, `aliases: list -> aliases.0 …
  aliases.- (append)`, `relationships.<key>: list -> …`, `relationships.<key>.<index>: object -> .relation, …`).
  This is the durable form: the static prose can only give generic examples, and a generic example is wrong for
  some class. Measured size: Character 33 lines / 2.3 KB, Element 19 / 1.2 KB, GeneralInfo 6 / 0.3 KB,
  Knowledge 3 / 0.4 KB (against `example_json` 21 KB for Character). It is not a replacement for
  `example_json` — the block carries no descriptions.
- Layer 2 resolves the parent container from the schema (`_declared_type_at`) and rejects `-` on a map or an
  object before it can become a literal key, naming the shape and the form to use
  (`'-' appends to a list, but 'events' is a map keyed by name (write 'events.<existing key>' (the keys are
  listed under REFERENT KEYS))`). `relationships.<name>.-` on a map-of-lists still appends.


### 11.7 Belief as answers: Questions / `thinks` (design note, unscheduled)

A schema refactor proposed after the s158 analysis. **Not in scope for
`fix/branch-update-hardening`**; its own branch, and 11.6.1/11.6.6 should be built on
the new shape if it lands first (the 11.6.6 supply half is name-independent).

The idea: refactor **Knowledge → Questions** and **`knows` → `thinks`**.

- A knowledge entry becomes a genuine **question** a character or group could ask
  (`KnowledgeItem.fact` → the question text; `type` / `status` / `source` / `importance`
  keep their meaning — a plan is a question, "what will we do about X?").
- A character's / group's belief is its own **answer**, stored on the entry:
  `thinks: dict[str, str | list[str]]` — free-form, keyed by the question slug. No enum:
  negatives ("doesn't know", "wrongly believes the Ember is cold") are just content.
- **`asked_in` / `answered_in`** on scenes/events, replacing `StoryEvent.learned`
  (`relationship_format.learned.target_type: knowledge` today) — the question's link to
  the narrative. Whether this is one field or two is undecided; a single field name
  covering both "asked" and "answered" is still open.

Why it is better than the current shape:

1. **Per-agent belief content, including negatives.** `knows` is an enum
   (`knows | believes | suspects | spreading | sees_through`) — it says *how* a character
   holds a fact, never *what* they think. "Unaware" does not exist as data: it is
   computed every render in code (`_annotate_entry_stances` / `_stance`). `thinks`
   makes belief content storable and removes the computed stance annotation.
2. **Question = shared axis, answer = per-agent.** The shared object is the question;
   each agent's answer is its own field — the truth-vs-belief split at the smallest
   scale (the same split the tiered-overseer north-star needs).
3. **The narrative anchor is the real gain.** Knowledge today has no link to a scene:
   decay/relevance only sees character→knowledge edges all at
   `default_importance: 75`, so fresh and stale knowledge score identically (s158:
   knowledge retrieved 3→11, scores flat; the judge claims channel is dominated by
   stale knowledge). `asked_in`/`answered_in` are two more `relationship_format` fields
   on `StoryEvent` (alongside `participants`, `setpieces`, `learned`), giving the graph
   question↔scene edges so a question answered last scene can outrank one answered 20
   scenes ago.
4. The `knows.*: knows | believes | …` ENUM CONSTRAINTS block drops out of the prompt.

Decided: `thinks` lives on **Character and Group only**; `asked_in`/`answered_in`
**replaces** `learned`; single-vs-two-field naming open.

Open points / costs:

- The answer stays in the character's entry payload: the entity graph edge record is a
  fixed-column union (`importance`, `relation`, `status`, `aliases`, `events`, `scenes`,
  `title`), so a free-form answer string is not an edge column — the edge only carries
  "has a belief about question X" + importance, as `knows` does today.
- Phantom keys get *worse* before better: a character can legitimately coin a new
  question, so `thinks` needs an explicit minting path (questions `add_new`, or an
  upsert `thinks.<new_question>: "…"`), and the 11.6.1 validator must consult the turn
  ledger and accept questions minted this turn. The `subjects` map cycle (11.6.5) gets
  sharper: questions must be processed before characters.
- Blast radius: schema (Knowledge → Question struct, `thinks`, `relationship_format.thinks`,
  two `StoryEvent` fields, drop `learned`), Knowledge + Character templates
  (`fact_placeholder` → question text, ENUM CONSTRAINTS, `example_json`), `context_retriever`
  (11.3 threshold, `_annotate_entry_stances`), graph (`graph_schema_classes`,
  `default_importance`), `format_templates.json` (Knowledge block, Characters `knows:` line,
  `rel_text`), `scripts/soak_health.py` + `scripts/analyze_run.py` probes, and the
  selftests encoding knowledge shapes (`selftest_knowledge_selection`,
  `selftest_branch_removal`, `selftest_null_entry`, `selftest_new_entry_ledger`,
  `selftest_recent_events`). ~10 files + both schema files + noschema regen.
- Comparability: breaks the judge mf claims channel against s154–s158 (knowledge-shaped
  claims) — one clean cut, then the numbers restart.

### 11.8 Knowledge relevance cliff, recency floors and entry numbering (deferred)

Measured in s164 (and s160): `knowledge retrieved` collapsed `32 → 1` mid-run and stayed
there. The cliff is in `_filter_entries_by_relevance`
(`rag/structured_rag/context_retriever.py`): `kept = {name: entry for name, entry in
entries.items() if scores.get(name, 0.0) >= threshold}`, fail-open only when `scores` is
**empty**. One edge makes it non-empty, and every unscored entry then scores `0.0` and is
dropped.

What feeds `scores["knowledge"]` (measured, not assumed):

- Inbound relationship fields targeting knowledge: `Character.knows` (`default_importance:
  75`), `Group.knows` (75), `StoryEvent.learned` (**`default_importance: None`** →
  `entity_graph_build.py:292` `importance=default_importance or 0` → weight 0 → contributes
  nothing).
- The traversal only seeds `SUBJECTS.cast_subjects()` (`initial_entities` is built from
  cast subjects only), so the `events`/`knowledge`/`arcs` subject `seed: true` flags never
  populate. **A `knows` edge is the only thing that can lift a knowledge entry to 75.**
- Knowledge `importance.score` is a different scale: s164 turn_019 is 12–55 (13@25, 13@20,
  13@30, 11@35, max 55). "Floor unscored entries at their own importance" is therefore
  dead on arrival — nothing clears 75.

Why the edge set is empty — the prompt tells the model not to write it:
`Character.defaults.knows_placeholder`, rendered as the `knows` comment in every Character
example JSON: *"Only include items where the character has a SPECIFIC stance that differs
from the default. A character who simply knows a confirmed fact does NOT need an entry
here — that's the default."* No engine code implements that default (grep across `rag/`,
`agents/summarizer/`, `utils/`: absent key = no edge = 0.0 = dropped). Group's placeholder
carries the same "differs from the default" framing. s164 wrote **1** `knows.` update in 20
turns (s163: 119 in 36; s159: 42); `learned.` writes stayed healthy (s164: 32) but weigh 0.

Landed on `fix/branch-update-hardening`:

- the placeholder string — asks for a stance on every fact the character learned;
- a thin-signal stopgap in `_filter_entries_by_relevance` — a `scores` map covering a small
  minority of entries is "no usable signal", not "the rest is irrelevant", so it fails open
  (s163: 59/87 scored = 68% vs s164: 1/69 = 1.4%).

Deferred (own branch, paired with 11.7 — the relevance signal it replaces is the one 11.7
reworks):

- **`_number` on every entry** (Character, Group, Element, KnowledgeItem), not just archive
  units. The archive formula `len(non-underscore keys) + 1` (`discovery.py:635-637`, driven
  by the schema default `unit_number_field: "_number"` on scenes/chapters/arcs) is only safe
  because archives are append-only; entries are not — `_apply_reidentify` folds by deleting
  the loser key, so `len+1` would reuse a number. Derive from `max(existing _number) + 1` (or
  a root counter), stamp at both creation sites (`add_new` in `discovery.py`, first-scene
  `population.py`), and carry the number with the entry on re-key. `_number` is
  underscore-prefixed → `strip_underscore_keys` keeps it out of the schema/example JSON while
  format templates still read it (that is how `(chapter 4)` renders).
- **Recency floors as a minimum, not an addition** (`kept = relevant ∪ floors`, per type):
  5 latest by `_number`, 5 most relevant by score *regardless of threshold*, and — for cast
  subjects — "latest mentioned", which **already promotes entities in the graph**:
  `context_to_search = current_context + "\n" + last_x_messages` →
  `_collect_scene_entities` regex mentions → `initial_entities` → `init_rel =
  decay_config.final_threshold` seeds → score ≥ threshold. So a separate mentioned floor is
  likely a no-op for characters/groups/elements (worth measuring before building) and is
  inapplicable to knowledge (not a cast subject; facts have no name to mention) — for
  knowledge the recency proxy is `_number` alone.
- **Where the floor lives** — the open design call. Wiring recency into the decay mechanism
  (so the newest N score above threshold by construction) avoids unconditional additions,
  but `unified_result` is consumed beyond the filter (`_select_relevant_events`, graph
  convergence, stance/render), so a recency term would leak into event selection and make
  scores a blend of two units. Recommendation: keep decay graph-pure and apply the floors as
  an explicit union at the filter/selection boundary, with a log line naming the channel that
  kept each entry — the floors then compose explicitly with `retrieval.cap` (elements 25,
  events 8): union first, floors exempt from the cap, the remainder trimmed by score.
- The knob already exists: `retrieval.recent` is declared per subject in the subjects map
  (`events {scenes: 3, chapters: 2}`, `arcs: 2`) and read via `SubjectDescriptor.recent_for`
  — extending it to entry subjects reuses the declared trait instead of adding a concept.
