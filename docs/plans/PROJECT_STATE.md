# DAYNA DSS — Project State & Session Handoff

*Hub doc for cross-session continuity. Last updated: 2026-12-01.*

Durable engine facts live in agent memory (magic-context); run-level forensics live in
`soak_optimization_plan.md` and `long_horizon_soak_plan.md`; this file holds **current position**,
the **decisions ledger**, the **sequenced queue**, and anything that exists only in conversation.

---

## Current position (2026-12-01, seed 610 era)

- Local model: `G4-MeroMero-26B-A4B-it-uncensored-heretic-NVFP4-W4ATTN-AWQ` (`tmp.sh`, seed tracked there). Cloud guide/judge on the router (`:5007`), judge `max_tokens` 32768.
- **Retrieval substrate shipped and validated** (s605–s610): verbatim message chunks stored in every driver, scene/event ids stamped onto chunks, scene ranges derived from the previous boundary (spans are the real 3-6 messages, chained), duplicate archive titles disambiguated, placeholder keys never committed. R10's prerequisites are all live.
- **Character/epistemic fields shipped**: values, goals and the `plan` KnowledgeItem type populate (16/16 characters by s610), `knows` renders as flat stance lines, beats now reach the writer (retrieval buckets), and the format templates render every populated schema field — audited by the hermetic suite `scripts/selftest_format_render.py`.
- **Archival is hierarchical**: `on_{unit}_archived` triggers make arc archival wait for a chapter, scene ranges are inclusive off-by-one correct, counters/tracking fields are engine-managed underscore fields invisible to the LLM.
- **Perf**: the s610 analysis attributed a non-scene turn at ~235s — DSS phase ~186s of which ~98s was non-LLM. Root causes found: a per-turn O(story length) docstore persist storm in chunk stamping (fixed in bulk, `88dd9d71`) and duplicate retrieval per turn (~10-15s, open). Next big levers are the scene-stable prefix and async DSS (`architecture_notes.md`, `async_dss.md`).
- Open decisions: Policy A (permissive minting of unnamed presences) vs Policy B (strict minting + R10 retrieval); the Prefix-A rebuild trigger (recommendation: scene boundary).

## Decisions ledger

1. **Unit cadence numbers are calibration, not truth** (2026-08-25). Unit lengths are goal-relative (D&D-campaign framing): scene/chapter/arc size depends on the campaign's intended scope. The schema's current numbers (chapter 4–8 scenes / hard 10; arc 3–6 chapters / hard 12) are one profile chosen low because test runs only produce ~7–10 scenes total — at true scale a 40-turn run is barely one episode.
2. **Machinery ≠ judgment.** Aggregation machinery (span math, archival chaining, caps, rendering) is scale-free and verifiable hermetically at any cadence. Boundary *judgment* ("is this a complete episode?") is only meaningful at realistic scale. Numeric bounds stay in prompts as anti-drift guardrails but become config-declared.
3. **Judge calibration ladder shipped** (long_horizon_soak_plan.md §28): never compare judge scores across cloud-model generations; each judge model is its own scale.
4. **Permissive minting, measured** (2026-12-01): unknown presences are minted on purpose (a presence may be revealed later), so name-level dedup can never catch synonyms; the cost is measured, not theoretical (s605: 10 of 14 post-cast characters unnamed). Policy A vs B is an open decision, not a settled rule.
5. **Stamps are programmatic, never LLM-authored** (2026-12-01): structural underscore fields (`_starting_scene`/`_ending_scene`/`_message_node`) are always restored from the engine's own computation — the LLM's value is ignored, not validated (s590: `_starting_scene: 21`).

## Sequenced queue

1. Validate the bulk-stamp fix and re-measure the non-LLM per-turn share (smoke on seed 611).
2. R10 mechanism (anchor → unit range → R4 scoped scan), the payoff of the substrate that just shipped; it also settles the Policy A/B decision with data.
3. Parallel-work/O(N) hygiene: the duplicate retrieval per turn, then re-audit per-turn costs against the new baseline.
4. Scene-stable prefix architecture (`architecture_notes.md` Wave 2, staged with A/B gates), then async DSS (Wave 3) — the two big unlocks.
5. Quality riders: knowledge stance rendering depth, deterministic `end.*` sync, threads (7.2), provenance guardrails (7.1).
6. R0 retrieval eval (replay-only infra) gating all threshold tuning; verbatim retrieval quality tier; dual-POV spreadsheet restructure.

## Run inventory (validity eras)

| Run | Status |
|---|---|
| `cyberpunk_thriller__4e29a512` | valid; post-ladder baseline, 3.5/5, analyzed |
| `fantasy_epic__551bcf41` | valid; 4.0/5 best-yet (old ladder) |
| cozy_mystery seeds ≤ 104 | historical only — pre-greedy-fix / pre-calibration eras |
| runs suffixed `_TRUNCBUG`, `_baseline` | preserved debris of fixed bugs (drain race, greedy decode) |
| dots-model-guided runs | dead class: free-tier endpoints reject long prompts with HTTP 400 |
| `shounen_adventure__*` s601–s610 | current era — MeroMero local + router cloud; analysis docs in `benchmarks/docs/` |

## Ops notes

- Gpu-touching runs go through the `gpu-quiesce` skill (never alongside the user's servers).
- `run_analysis_method.md` is the canonical analysis workflow; `analyze_run.py` + `deep_timing.py` produce the bulk, then prompt-level attribution via `dss_calls.jsonl`.
- Hermetic suites in `scripts/`: `selftest_memory_fidelity.py`, `selftest_format_render.py`.
- Log-line timestamps can be misleading when the engine's stdout is buffered — trust the harness's internal phase timers and `dss_calls.jsonl` durations, not line gaps.

## Where things live

- `docs/plans/*.md` — per-topic plans (this directory)
- `docs/plans/architecture_notes.md` — subject order, compilation, prefix architecture
- `docs/plans/retrieval_plan.md` — read-side ranking + R10
- `docs/plans/performance_optimization.md` — perf levers and status
- `docs/plans/quality_enhancements.md` — schema quality items and rollout order
- `todo.md` — user-maintained TODO (far-future UI/engine items)
- Agent memory — durable engine facts: schema-driven stamping, graph construction rules, underscore invariants, gate architectures.

---

## Appendix: fix-batch label glossary

These labels were coined per analysis session; several reuse letters across eras, so
they are grouped by when they were coined. Full detail lives in soak_optimization_plan.md /
long_horizon_soak_plan.md sections noted in parentheses.

**Soak build era (2026-08-09)**
- M1–M5: original harness build milestones (fixtures → cloud client → orchestrator → report → run_tests wiring).

**48ec5b7f mechanism analysis (2026-08-11)**
- M1 instr_prompt opens with guide's verbatim first-person turn · M2 weak local model plants its own repeated imagery · M3 third-person hard rule buried vs "adhere loosely" · M4 subjects byte-frozen across turns (first-scene early-return skip) · M5 latent seed-keyed instruction-cache reuse.

**Perf/quality split, seed-77 prep (2026-08-11)**
- P-P1 add_new dedupe + caps (8→4/call, 120 total) · P-P2 negative short-circuit (NO/UNCHANGED/empty ⇒ skip branch) · P-P3 _execute_action returns (stop, gate_failed, skip_children).
- Q-P1 population re-run wipe (population-once marker) · Q-P2 director imagery feedback loop · Q-P3 notes stored but never surfaced · Q-P4 beats referencing never-planted entities · Q-P5 verbatim quoting persists.

**Audit-fix batch (2026-08-12)**
- #1 auditor capability awareness ("unassessable" status + DSS-capability context) · #2 max_scene_part_messages budget split (default 12) · A2 ElementMap trigger reorder [add_new, gate_check] · A3 population-runs-once marker in general_info.json. (A1 superseded by #2; A5/A6 same day below.)

**Importance batch (2026-08-13)**
- A1 entry-level importance field on entries (+ importance_detail_threshold) · A2 events map-level trigger collapse · A3 importance-weighted rendering (full/dormant/roster tiers) · A4 data-driven list_template lookup (fixed {item_name}_list mismatch) · A5 latest-exchange scope + internal-history bound · A6 identity-binding blocks (name1/name2) across 5 character templates.
- B1 recall horizon clamp (--turns − 2) · B2 retention "reached" flag (due-and-reached denominator) · B3 spreadsheet beat alignment + NAME EXACTLY propagation.

**Five-fix batch (2026-08-14)**
- F1 _clean_generated_instructions meta/deferral strip · F2 gen requirements (#10/#12/#13) + reply hard rules (no hand-over endings/self-narration) · F3 per-paragraph dss_directive word caps · F4 judge calibration (planted-note filter, memory grounded in stored fields, judge fed extracted instruction block) · F5 NAME EXACTLY in initial-population templates.
- F7–F9 (second pass, 2026-08-15): merge dup notes c14/c26 · in-window planted-note grading · judge retry on non-JSON · report attribution guide_failure vs dss_retention_loss.

**45adee46 post-mortem (2026-08-15)**
- H1–H4 analysis hypotheses: H1 instruction-block repetition · H2 reply transcription mechanism · H3 current_scene staleness/lag · H4 note engagement + judge artifacts.
- F1 drop frozen `what` headline → redirected by user into CurrentScene.now query_branch template + remove SceneState query action · F2 inject live location into prompts · F4 reply-prompt reorder (rejected by user) · F5 reply-repetition guard (reworked engine-native).

**Type 2 slowdown levers (2026-08-14)**
- L1 stricter transition prompt + cooldown floor · L2 bound the events pass (skip_query on events trigger, current-scene-only Importance updates) · L3 compact events render.

**Instruction-loop batch 14714d8e (2026-08-15)**
- C1 log state["context"] to turn dirs (context.txt) · P1a CURRENT SCENE recap at top of instruction-generation prompt · P1b specific_time must advance every exchange · P2a no imagery reuse unless deliberate callback · P2b prop/verb overlap regen guard (LCS ≥ 120) · P3 guide beat-steering (PARKED) · P4 cloud retry with parse-error feedback + report attribution fix.
- TR1–TR5 prefix-order template transforms (per-entry name to tail, entry_name tail, branch_list tail, population descriptor tail, importance value block tail).

**mark_field restatement (2026-08-15)**
- Options a/b/c user's marker ideas; Option d adopted: size-gated _context_restatement (auto/always/never, 10k-char threshold) replacing whole-map tails.

**select_entries_to_update (2026-08-14)**
- (i)/(ii) stage designs → (ii) one combined call chosen; (a)/(b) processing choice → (a) whitelist-gated traversal chosen; C3 selection fail-open strictness (raw response must start `[` AND parse flat).

**Anti-repetition batch b884af4a (2026-08-16)**
- P1 recently-used props ring in instruction generation · P2 semantic prop-overlap regen naming offending props · R1 negative exemplars (DSS's own last replies quoted as anti-patterns) · R2/R3 proposed, not shipped (superseded by later guards) · R4 repetition_penalty 1.0 → 1.15.
- S1–S3 storage hygiene (DEFERRED): S1 dedupe strengthening · S2 importance decay / used-recently flag · S3 render-order rotation + stale threshold fix (soak_optimization_plan.md §30).

**Rolling message summaries (2026-08-16)**
- a/b mentioned-subjects storage fork → (b) recommended (ride inside summary text); sticky window lock (last-20-or-last-5-scenes, held until next scene turn).

**Refactor casualty classes (2026-08-24)**
- T1–T3 earlier user refactor rounds (pre-session); T4 = the big split-and-shrink pass — casualty classes fixed: lost import block, module-globals stranded, missing self, decorator contradictions, lost return statements.

**Retrieval substrate + archival hierarchy (2026-11/12)**
- Verbatim chunks in every driver · scene/event stamping with identity from key/title · scene ranges `prev end + 1` · bulk chunk stamping · duplicate-title disambiguation · placeholder-key guard · `on_{unit}_archived` triggers · underscore structural fields · inclusive off-by-one bounds · validation consolidation (`_generate_validated_entry`).

**comparison.html roadmap (standing)**
- P0 Canon Synopsis / P0 Epistemics / P1 continuity probe + export-import / P2 similarity guard + ledger pack + dyad canonicalization / P3 polish tier. Order decision: Synopsis BEFORE Epistemics.

**Test ladder (2026-08-25)**
- Tier 1 hermetic stress (300–500 scripted cycles) · Tier 2 single 100-turn live run (compressed cadence) · Tier 3 chained-session campaigns via export/import. (Collides with the older seed-82 "Tier 1/2/3" fix tiers: engine bugs / spreadsheet plants / reply-quality design.)