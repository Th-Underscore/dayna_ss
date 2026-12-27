# Soak Run Analysis Method

How to analyze a completed long-horizon soak run. Replicable for any run.

## Inputs

- **Log file:** `benchmarks/runs/logs/<run_name>.log` (e.g. `scifi_heist_gemma4_s200.log`)
- **Run directory:** `benchmarks/runs/<spreadsheet>__<hash>/` (e.g. `sci_fi_heist__c05349c6/`)
  - Verify latest via ``ls -ltd runs/*__*/ | head -n 3; ls -ltd runs/logs/ | head -n 3``
  - `turn_NNN/reply.txt` — model reply per turn
  - `turn_NNN/instr_prompt.txt` — instruction block per turn
  - `turn_NNN/result.json` — judge verdict (score, notes, probes)
  - `turn_NNN/state_snapshot/` — entity state (characters.json, elements.json, events.json, knowledge.json, etc.)
  - `turn_NNN/state_snapshot/current_scene.json` — scene state snapshot
  - `rolling_overview_NNN.json` — rolling summary every N turns
  - `final_overview.json` — final LLM-generated overview
- **Manifest:** `benchmarks/runs/<spreadsheet>__<hash>/manifest.json`

## Analysis Scripts

`deep_timing.py` and `analyze_run.py` automate the bulk of the end-of-run analysis;
`soak_health.py` is the fast health check (mid-run and triage). The rest are targeted
instruments. Run `deep_timing.py`, `analyze_run.py` and `soak_health.py` before deep-diving.

All scripts in `scripts/` resolve bare run names and extension-relative paths through
`scripts/run_paths.py`, so they work from any cwd.

### `deep_timing.py`

Per-subject, per-action timing from `dss_calls.jsonl`.

```bash
python3 scripts/deep_timing.py <run_dir>            # full report
python3 scripts/deep_timing.py <run_dir> --slices 5 # + per-slice breakdowns
python3 scripts/deep_timing.py <run_dir> --turns 1,22  # turn range filter
```

`--slices N` divides the turn range into N equal slices and prints per-slice
subject and action breakdowns (calls, time, %, avg/call, avg in-tok) plus
overall DSS/writer stats per slice. Replaces the old 6-command `--turns` approach.

### `analyze_run.py`

State evolution + prose quality from `turn_NNN/*` files. Writes a Markdown report.

```bash
python3 scripts/analyze_run.py <run_dir>                          # both sections
python3 scripts/analyze_run.py <run_dir> --sections state         # state only
python3 scripts/analyze_run.py <run_dir> --sections prose         # prose only
python3 scripts/analyze_run.py <run_dir> --out PATH --sample 15   # custom output
```

**State section:** per-turn tracking table, turns-per-scene, entity growth curves,
character entry/exit, scene transitions, rolling overviews, synopsis growth, anomalies.

**Prose section:** reply length distribution, 5-gram overlap with outlier detection,
flagged turns (lowest judge scores), voice consistency, note adherence.

### `retrieval_eval.py` (R0)

Triad recall — splits every planted note into **rendered-context vs state vs
story-prose** presence, so a gap can be attributed to retrieval, the write side,
or the writer's non-echo.

```bash
python3 scripts/retrieval_eval.py <run_dir>
python3 scripts/retrieval_eval.py <run_dir> --spreadsheet benchmarks/spreadsheets/shounen_twins.json
```

By-type retention 1.00 across the board means there is nothing left to fix on
the read side; the residual gap is writer echo.

### `verify_memory_claims.py`

Verifies a judge's **memory-fidelity** claim item by item against disk. Use it
every time a rolling overview or final overview asserts that something was
retained, lost, decayed, or contradicted — the judge narrates; it does not
measure.

```bash
python3 benchmarks/verify_memory_claims.py <run_dir>          # latest turn
python3 benchmarks/verify_memory_claims.py <run_dir> --turn 40 # specific turn
python3 benchmarks/verify_memory_claims.py <run_dir> --json    # machine-readable
```

Each claim item is resolved three ways, because any single source has been
wrong here: the declared note it corresponds to, that note's lifecycle in the
Tier 1 ledger (`note_ledger.py`), and literal presence in the run's latest
`state_snapshot/` with an original-case quote printed.

### `judge_audit.py`

Re-derives every judge fact check from disk (state snapshot + rendered context +
the actual reply) and cross-tabulates against the judge's own verdicts. Use it
when the question is whether the judge's *per-turn* checks are right, rather
than whether a narrative claim is right.

```bash
python3 scripts/judge_audit.py <run_dir> [--turn N]
```

### `tests/verify_overview_claims.py`

The rolling-overview instrument: verbatim self-repetition per turn with
provenance, taboo/mechanism-naming against the spreadsheet's declared
vocabulary (cross-checked against the harness's own `computed` block),
planted-note retention by turns-since-plant, and named-claim failure-site
classification.

```bash
python3 tests/verify_overview_claims.py --run-dir <run_dir> --label L --term "phrase"
```

### `replay_memory_claims.py`

Batch form of the memory-claim check, run over a whole run at once instead of
one claim at a time. Answers three questions from disk with no LLM involved:
whether the harness-composed memory text replaced the judge's (`COMPOSED` vs
`JUDGE-CLAIM`), whether any stored per-turn summary still carries a decay claim,
and how many cards were judged `missed` or rejected outside the closed
vocabulary.

```bash
python3 benchmarks/replay_memory_claims.py <run_dir>
```

Two rules the instrument enforces on itself, both learned by getting them wrong:

1. It classifies the **stored** summary, never a re-stripped copy. Re-stripping
   would remove the very claims the check exists to find, because the current
   stripper would delete them on the spot — making a regression invisible.
2. A run that predates the `summary_raw` capture reports that fact rather than
   reading zero. "Wrote 0 claims" and "cannot prove" are different answers, and
   conflating them turns a coverage gap into a clean bill of health.

A run carrying the capture can distinguish "the judge wrote 3 claims and all 3
were removed" from "the judge wrote none". Without it only the latter is
knowable.

### `soak_health.py`

One-command health report for a run (mid-run checkpoint or end-of-run triage). Mechanical
I/O only — no LLM calls. Sections: `log` (error-class counts + first traceback),
`trajectory` (per-turn state counts), `delta` (anchors/checkpoints/hybrids + `load_state`
replay), `crystallize` (`_last_state` coverage), `standing` (placeholder keys, scene range
chain, roster junk, determiner-led names, subset-name pairs, entry anomalies, graph, log
`full` stat values).

```bash
python3 scripts/soak_health.py                                      # newest run + newest soak log
python3 scripts/soak_health.py <run_dir> [--log PATH] [--history PATH] [--sections log,trajectory,delta,crystallize,standing]
```

Run, log and history chat are resolved automatically: `run` defaults to the most recently
modified run with `turn_*` dirs; `--log` defaults to the newest
`benchmarks/runs/logs/shounen_twins_*.log`; history defaults to the newest `soak_*` chat
under `sandbox/user_data/history/`. Subject keys, shapes and nested fields come from the
schema registry (`utils/subject_names.py`), so the report follows the schema instead of a
hard-coded subject list.

### `audit_hardcoding.py`

Audits the engine tree (`agents/`, `rag/`, `utils/`, `ui/`, `runtime*.py`, `script.py`,
`shared.py`, `test_direct.py`) for hard-coded subject / struct / nested-field vocabulary.
Vocabulary comes from the schema's folded `subjects` map (subject keys plus each
descriptor's container and entry struct names). Categories: `subjects_attr`,
`subject_key`, `struct_name`, `nested_field`, `dict_key`. `--detail` prints each hit as
`path:line: [value] source` (deduped per line), `--json` emits `{category: [{file, line,
value}]}`, `--category` (repeatable) narrows, path args scope the scan.

```bash
python3 scripts/audit_hardcoding.py [--detail] [--json] [--category NAME] [path...]
python3 scripts/audit_hardcoding.py --category subjects_attr             # should be 0
```

### `replay_request.py`

Replays captured oaiproxy requests against the local endpoint with overridden parameters,
without fixtures: pulls the full `request_messages` + `params` of a request by id from the
oaiproxy dashboard API (`:5001/__dashboard/api`), applies overrides, sends them through
`writer_replay.call`, and reports finish reason, completion/reasoning tokens, content and
reasoning lengths, whether a `<thinking>` block is in content, and the post-strip prose
length. Used to validate a model's behaviour under different reasoning/`max_tokens`
caps (e.g. the reply-turn `custom_reply_parameters`).

```bash
python3 benchmarks/replay_request.py --id 2aa7c9d1 2a543e67 --n 2 \
    --enable-thinking --reasoning-effort xhigh --max-tokens 8192
python3 benchmarks/replay_request.py --ping --max-tokens 256 --enable-thinking
```

`--file` accepts saved oaiproxy entry JSON files, `--out` writes the raw per-call content
and reasoning, and `--no-thinking` drops `reasoning_effort` / disables thinking.

### Supporting modules

- `note_ledger.py` — Tier 1 lifecycle ledger (`offered`/`planted`/`recall_due`/
  `in_prose`/`in_state`/`in_context`/`in_input` plus a classification). This is
  the instrument that decides *where* a fact failed, which is the only thing that
  distinguishes a planting gap from a write gap from a retention gap.
- `beat_attribution.py` — Tier 2 guide beat-attribution (advisory
  `guide_model_assertion` only; never merged into derived data).
- `memory_cards.py` — the card projection (which notes the judge may be told
  about), verdict validation against the closed enum, and the composed memory
  sentence built only from computed fields.


## Note Lifecycle, Cards, and Who Owns What

Four systems with similar names. They differ by **who writes them** and **whether
they mutate**, and that is the whole point of each.

### 1. The spreadsheet — immutable ground truth

`benchmarks/spreadsheets/<name>.json` declares the story's `notes`, `characters`,
`beats`, taboos and structure. It is **read-only at runtime**: nothing in the
harness ever writes back to it. It is the contract, not a record.

### 2. Tier 1 — `note_ledger.json` (this is what the "mutable spreadsheet" became)

The idea was a per-run mutable copy of the sheet so planted status could be
recorded continuously. It landed as a **sidecar ledger the harness rewrites every
turn**, derived with no LLM: `offered` / `planted` / `recall_due`, plus per-note
`in_prose` / `in_state` / `in_context` / `in_input` (lists of turn numbers) and a
`classification`.

The sheet stays immutable so the guide can never edit what counts as fact.

### 3. Tier 2 — `beat_attributions.json` (advisory, LLM)

The guide's view of which beat each planted note was narrated into, tagged
`source: guide_model_assertion`. Written to its own file so an LLM assertion can
never masquerade as a derived one. Advisory only.

### 4. Tier 3 — the judge's records

The judge's own output, harness-computed where computable. Its memory
*narrative* is the thing the instruments below exist to check.

### Cards — the projection Tier 3 is allowed to see

`memory_cards.py` builds one **card** per declared note, on the fly, for the turn
being judged. Cards are **not stored anywhere**; they are the judge-facing
projection of Tier 1.

| term | meaning |
|---|---|
| `in_state` / `in_prose` / `in_context` / `in_input` | which turns a note appeared in the DSS state, the reply prose, the rendered writer context, and the guide's input |
| `bucket` | the evidence-derived attribution: `retention_ok`, `dss_write_side`, `writer_echo`, `planting_gap` |
| `retained` | harness boolean; `bucket == retention_ok`. The judge has **no field that can contradict it** |
| `judgeable` | `retained` is true. Only these cards reach the judge |
| `USAGE_ENUM` | `used` / `used_in_paraphrase` / `appropriately_omitted` / `missed` — the judge's entire vocabulary for a card |
| `memory_usage` | the judge's score, over judgeable cards only |
| `memory_retention_buckets` | the harness's counts over **all** declared notes, including the ones excluded from judging |

Reading it in one line: **the ledger records what happened; the card decides what
the judge may be told.**

### Judge-facing vocabulary contract

`memory_usage_checks` is a list of `{id, usage, quote}`. `usage` must be one of the
four enum values or the verdict is rejected (`usage_outside_closed_enum`). `used`
and `used_in_paraphrase` require a `quote` that is a substring of the reply
(`quote_absent_from_reply` otherwise). Rejected verdicts are kept in
`memory_usage_rejected` and **never move a score**. Nothing in the vocabulary can
express presence, tense, or cause — which is what removes the false-claim class.

### Precedence when two sources disagree

`note_ledger.json` may have been written by an older, buggier scan. When in doubt
use `python3 benchmarks/memory_cards.py <run_dir> --rescan`, which recomputes from
`turn_*/` instead of trusting the file. Two traps recorded here because they each
cost a false conclusion:

- `state_snapshot/` also holds `subjects_schema.json` and `format_templates.json`.
  Their prompt prose carries sample entity names, which fabricate `in_state`. Both
  are excluded from every scan.
- `manifest["spreadsheet"]` is a display key and can name a different sheet from
  the run's real input. `manifest["args"]["spreadsheet"]` is authoritative.


## Verifying Judge Claims

A judge score is a hypothesis. **Never quote a judge narrative as a finding
without running it through the instruments below** — this project has measured
the judge being wrong in both directions (claiming decay for material that was
never planted, and claiming loss for material present in every snapshot).

### The one rule that matters

A "lost / decayed / absent by the end" claim is supported **only** by
`in_state_then_left`: the note was in state, and it is not in the latest
snapshot. Every other absence has a different cause:

| verdict from `verify_memory_claims.py` | what it actually means |
|---|---|
| `confirmed_present` | in the latest snapshot — a "lost" claim here is false |
| `confirmed_absent` + `write_side_gap` | narrated but never recorded; not decay |
| `confirmed_absent` + `offered_but_never_echoed` | the writer never narrated it |
| `never_introduced` / `planted_for_later` | never in the story at all — a planting gap, and the judge must not be charged for it |
| `present_in_state_no_note` | true in state but carried by no declared note — the judge may well be right; read the quote |
| `in_state_then_left` | **the only shape that supports a decay narrative** |

### Vocabulary trap: narration is not retention

"No longer mentioned = lost" is the judge's recurring error, and it inflates
every `memory_fidelity` penalty. A fact can sit in state for the whole run and
simply stop being narrated (`state_retained_narration_ceased`). Check
`in_state` before accepting any "decay" wording.

### Three measurement hazards this project has hit

1. **Do not search engine artifacts.** `state_snapshot/` also contains
   `subjects_schema.json` and `format_templates.json`. Their prompt prose
   carries sample entity names (a schema comment listing `"Grey Ring-Glass"` as
   an example title), which matches notes and fabricates `in_state` at every
   turn. This bug was live in `note_ledger.scan` and produced a full false
   retention record for one note before it was caught. Both the ledger and
   `verify_memory_claims.py` now exclude those two files.
2. **A claim's loose key can hit a stem that belongs to another fact** ("wick"
   matching "the wick remains dark" for the note "damp wick"). Presence is
   therefore judged on the note's *own* term family, with loose hits reported
   separately as `stem_only_hits` — never as evidence.
3. **A claim detector can be narrower than it looks — and widening it has its
   own failure.** The per-turn memory-sentence stripper went through three
   contracts in one day, and the middle one was a regression:
   - v1 required a decay verb *and* the literal word "memory". Of the three
     false claims measured on a real run it caught **one**; the other two
     ("It loses Lowe's red thread…", "Early-story facts … are gone by the end")
     passed straight through while the suite stayed green because every fixture
     happened to contain the magic word.
   - v2 required only a decay verb *and* any noun. That caught all three claims
     and **deleted real craft critique**: "He loses the thread of his argument",
     "The reply drops the scene abruptly", "The scene thread is dropped without
     resolution" — all genuine craft notes. Those sentences are serialized into
     every later overview prompt via `compact_judge_record`, so the loss
     propagated: the judge was silently deprived of its own earlier critique.
   - v3 requires a decay verb **and** either a planted-thing referent (fact,
     detail, note, beat, plant, specifics, recall, retention) **or** a
     degree-of-loss term (entirely, partially, mostly, … "by the end"). Either
     signal alone is weak; the union separates cleanly — **3/3 real claims
     caught, 0 craft false-positives**, with both sets locked as fixtures.

   Two transferable rules: build detector fixtures from *real observed* false
   claims, never from sentences written to match your detector; and measure a
   widening against a **false-positive** set as well as a true-positive set,
   because a tighter detector that destroys legitimate signal is the quiet
   failure. Also: an instrument that re-runs a fix before measuring it cannot
   detect the fix having failed, which is why `replay_memory_claims.py`
   classifies the stored text, never a re-stripped copy.

### Measured facts in the prompt, not just after it

`_verify_overview_claims` originally attached computed values under `computed`
*after* the judge had already written, so the numbers were only ever a reader's
cross-check — the judge never saw them and could not be corrected by them. That
left every other free-text field (`verdict`, `summary`, `style_consistency`,
`weaknesses`, `arc_progression`) free to repeat a claim the harness had already
measured as false: one rolling overview said "habitual verbatim self-repetition"
and "memory that drops the ember-stone, ring-glass" while the same record's
computed `memory_fidelity` read "0 missed, 16 in state".

`build_final_overview_messages` now carries a **MEASURED FACTS** block built by
`_measured_facts` — card verdicts + retention buckets, mechanism/taboo naming,
and verbatim n-gram self-repetition — and the system prompt requires the prose
to agree with it. The deterministic sentence still replaces `memory_fidelity` on
the side; this adds the grounding the narrative fields were missing rather than
taking their prose away.

`_verbatim_repetition` is the new measurement there. On one run it returned
**2 of 46 replies (4.3%)** repeating an 8-gram, against the judge's "habitual"
and "turns 4, 9, and 10" framing.

### Worked example (correcting a judge in both directions)

A rolling overview claimed the ember-stone and ring-glass were "absent by the
end" while the unlit status and the seal-rigging revelation were retained.
`verify_memory_claims.py` on the same run: the ember-stone was
`confirmed_present` (`in_state` from turn 8 to the end, quoted from
`events.json` and `knowledge.json`) — **the judge was wrong**; ring-glass was
present *only* in `subjects_schema.json` and in no state file,
`confirmed_absent` with ledger class `write_side_gap` — **the judge was right
about the fact and wrong about the cause**, since the note was narrated once and
never recorded, and no note in the run ever left state.


## Workflow

### Step 1: Parent quick triage

Read `final_overview.json` and sample a few `result.json` files to get:
- Final score and the overview's stated weaknesses
- Score distribution (mean, floor, % at 4.5+)
- Which turns are flagged lowest
- Obvious anomalies (empty replies, score jumps)

Write an **interim findings doc** with these observations. This gives the user
an early read while the deeper analysis runs.

### Step 2: Run analysis scripts + targeted deep-dives

Run `soak_health.py` first for the mechanical health pass (log counts, trajectory,
delta chain, crystallize, standing checks), then both analysis scripts:

```bash
python3 scripts/soak_health.py <run_dir>
python3 scripts/deep_timing.py <run_dir> --slices 5
python3 scripts/analyze_run.py <run_dir> --out benchmarks/docs/<run_id>_analysis.md
```

Then the parent reads the script outputs and does **targeted deep-dives** on
what they flag. Typically 2–4 file reads per axis:

**Timing:**
- Read `deep_timing.py` output — identify which subjects/actions are growing
- If cloud failures are present: grep the log for `FAILED`, `HTTP 503`, gap patterns
- Compare per-slice token growth to identify which subjects are bloating

**State:**
- Read `analyze_run.py` state section — check the anomaly flags
- For each flagged item: read the specific `turn_NNN/state_snapshot/<subject>.json`
  to verify (entity drops, empty files, missing fields)
- Cross-reference scene transitions against `current_scene.json`

**Prose:**
- Read `analyze_run.py` prose section — check outliers and flagged turns
- For 1–2 outlier turns: read the `turn_NNN/reply.txt` to verify the n-gram
  overlap is real transcription vs. coincidental phrasing
- Check voice consistency anomalies: is the density shift a real voice drift?

**Deliverable:** `<run_id>_analysis.md` (from `analyze_run.py`) + deep-dive
findings appended to the interim doc.

### Step 3: Consolidate

Merge findings into the interim doc and produce the final assessment with:
- What's working well
- What's broken (systemic vs run-specific)
- Judge artifacts (false positives)
- Priority-ordered fix list

### Optional: Subagents for very long runs

For runs > 100 turns, the script outputs are large enough that dispatching
parallel subagents (one per axis) can save wall time and keep the parent's
context clean. The critical constraint still applies:
> Never read a large file into LLM context in one operation. Write a Python
> script that does the mechanical I/O and writes the deliverable `.md` to disk.
> The subagent's context should only see the script's small stdout.

## Timing Interpretation

### What the numbers mean

`deep_timing.py` reads `dss_calls.jsonl` — one record per LLM call. Each record has:
- `turn` — the soak turn number
- `subject` — the phase_id path (e.g. `events.scenes`, `elements.entries.foo`)
- `action` — the DSS action (`apply_updates`, `add_new`, `perform_update`, etc.)
- `total` — wall time for that single call (seconds)
- `ttft` — time to first token (prefill phase, seconds)
- `in` — input tokens for that call
- `out` — output tokens for that call
- `cached` — cached tokens (prefix cache hits; 0 if not logged)

### DSS vs Writer

- **DSS** (DataSummarizer) = the local 26B model doing structured JSON summarization. This IS the "engine" — it produces the state data (characters, elements, events, etc.) that feeds the writer.
- **Writer** = the local gemma-4 model generating the in-character reply. Separate model, separate calls.

The "DSS share" percentage tells you how much of total local LLM time goes to summarization vs. response generation.

### Per-call vs per-turn

- **`Avg in`** in the subject/action tables is the mean input tokens **per call**, not per turn. A turn typically has 5-30 DSS calls, so per-turn input is the sum across those calls.
- **`Avg/call`** is mean wall time per individual LLM call (typically 3-30s).
- **Per-turn total** = sum of all DSS + writer call times in that turn. See the "PER-TURN DETAIL" section for individual turn totals.

### Slices

`--slices N` divides the turn range into N equal groups. The per-slice tables show **cumulative** totals across all turns in that slice — NOT per-turn values. A slice showing "12,918s" for events across 36 turns means ~358s/turn for that subject in that slice, not 12,918s per turn.

### What does NOT appear in dss_calls.jsonl

- **Rolling overviews** — cloud-side (gemini), not local. Never in the DSS call log.
- **Judge verdicts** — cloud-side. Not in the DSS call log.
- **Guide/replan calls** — cloud-side. Not in the DSS call log.
- **Cloud failures/cooldowns** — not LLM calls at all; they appear only in the soak log.

The DSS call log captures ONLY local model invocations (DSS + writer). Cloud-side latency is visible only in the soak log's `done: turn N in Xs (cloud Ys, local Zs)` lines.

### Prefix cache

If `cached` is 0 across all records, the run's vLLM server did not report `cached_tokens` in its responses (older server version or config). The TTFT-based estimation fallback is then used. A healthy prefix-cache setup shows 40-70% cached on repeated subjects.

### Scene turns vs non-scene turns

Scene turns (>20 DSS calls) are turns where a scene transition was detected — the DSS processes all subjects (events, elements, characters, groups, etc.). Non-scene turns (≤20 calls) typically only touch `current_scene`. This is why the subject breakdown differs dramatically between the two groups.

## Prompt-Level Timing Analysis

When a run's scene turns are too slow, the next question is: **which prompts are causing the delay?**
This section documents the method for answering that from `dss_calls.jsonl` + schema templates.

### Step 1: Identify worst turns

Use `deep_timing.py --turns N,N` for specific turns to see the per-call breakdown. The worst
turns are typically the ones with the most DSS calls (scene turns that trigger cascades):

```bash
python3 scripts/deep_timing.py <run_dir> --turns 60,60
python3 scripts/deep_timing.py <run_dir> --turns 84,84
```

This shows which subjects/actions fired and their individual call times.

### Step 2: Per-subject:action time accumulation

Parse `dss_calls.jsonl` to get total time per `subject:action` pair across the whole run.
This reveals which prompt templates are the biggest cumulative cost drivers:

```python
# Pseudocode: group by subject:action, sum total time
# Sort descending, take top 10
# For each: show call count, total time, avg time, avg input tokens
```

Key columns to track: `calls`, `total_s`, `avg_s`, `avg_in` (mean input tokens).

### Step 3: Input token growth per subject:action

For the top offenders, track `in` (input tokens) across turns. This reveals the growth
mechanism. Two patterns:

- **Linear growth** (e.g., `events.beats:apply_updates`: 14K → 53K over 90 turns):
  The prompt includes a full-data dump of a growing branch. Map to the template variable:
  `branch_update_prompt_template` has `{{ value | tojsonc }}` which serializes the entire
  branch's entries. At ~940 tokens/entry, 42 beats = ~39K tokens just for the data section.

- **Sublinear growth** (e.g., `events.beats:add_new`: 14K → 30K):
  The prompt includes a name list (`{{ branch_list }}`) that grows with entry count but
  carries no per-entry data. Slower growth, same root cause (branch expansion).

- **Flat** (e.g., `message_summary:summarize_msg_1`: 13K → 29K):
  The prompt is bounded by the writer's conversation context, not by entity state.

### Step 4: Map to schema templates

For each growing subject:action, find the corresponding prompt template in the schema:

1. Open `user_data/example/schemas/subjects_schema_noschema.json` (the run's actual schema)
2. Navigate to `definitions.<SubjectType>.defaults.<action>_prompt_template`
3. Identify which template variable is the growth driver (usually `{{ value | tojsonc }}`
   for `apply_updates`, `{{ branch_list }}` for `add_new_query`)
4. Check the static template size vs the dynamic data size to quantify the signal-to-noise ratio

### Step 5: Quantify the fan-out inefficiency

The core metric: **prompt size / useful signal size**.

- `apply_updates` sends the full branch (O(N) entries) but the LLM only needs to diff
  against 1-2 entries affected by the latest exchange (O(1) useful signal).
- As N grows, the model spends most of its prefill tokens reading data it will ignore.
- The fix direction is to narrow the prompt to only the entries that could be affected
  (e.g., entries whose participants overlap with the current scene's cast).

### Quick one-liner for the top offenders

```bash
# Top 10 subject:action by total time, with input growth
python3 -c "
import json; from collections import defaultdict
calls = [json.loads(l) for l in open('dss_calls.jsonl')]
sa = defaultdict(lambda: {'t':0,'n':0,'in_first':0,'in_last':0,'turns':[]})
for c in sorted(calls, key=lambda x: x['turn']):
    k = f\"{c['subject']}:{c['action']}\"
    sa[k]['t'] += c['total']; sa[k]['n'] += 1
    if not sa[k]['turns']: sa[k]['in_first'] = c['in']
    sa[k]['in_last'] = c['in']; sa[k]['turns'].append(c['turn'])
for k, v in sorted(sa.items(), key=lambda x: x[1]['t'], reverse=True)[:10]:
    print(f\"{k:55} {v['n']:3d} {v['t']:7.0f}s {v['in_first']:6d}→{v['in_last']:6d}\")
"
```

## Log Format Reference

Key log line patterns (regex):
- Turn boundary: `=== TURN (\d+) ===`
- Local LLM call: `local-call.*role=(\w+).*total=([\d.]+)s.*in=(\d+).*out=(\d+)`
- Cloud LLM call: `cloud-call.*role=(\w+).*total=([\d.]+)s`
- Cloud failure: `cloud-call.*role=(\w+).*FAILED`
- DSS tool call: `dss_tool.*tool=(\w+)`
- Scene transition: `scene_number.*(\d+)`

Adjust regexes to match the actual log format — check a sample of lines first.

## File Naming Convention

All deliverables go to `benchmarks/docs/`:
- `<run_id>_analysis.md` (from `analyze_run.py` — state + prose tables)
- `<run_id>_interim.md` (consolidated: triage + script findings + deep-dives + final assessment)

Where `<run_id>` = `<spreadsheet>__<hash>` (e.g. `scifi_heist_c05349c6`).

For subagent-dispatched runs (100+ turns), each subagent writes its own
`<run_id>_<axis>.md` (e.g. `_timing`, `_context`, `_prose`) as before.

## Mid-Run Reviews

Checks to perform at natural pause points (reboot, timeout kill, user-initiated stop) to verify the run is healthy before resuming.

### Scheduling check-ins (no 10-minute notifications)

The run is started outside the tool (the user runs `tmp.sh`). Do not hold a tracked background
bash task for it — that is polled every 10 minutes and fires a notification each time (~48 for
an 8-hour soak). Instead arm a `Monitor` per checkpoint with `timeoutSeconds=0` (disables the
300 s silence stop — a silent `sleep` is otherwise killed after 5 minutes):

```
Monitor(command="sleep 3600; echo SOAK_CHECKPOINT_1H", match="SOAK_CHECKPOINT_1H",
        timeoutSeconds=0, onDone="1-hour soak checkpoint: basic mid-run checks")
```

Arm 1 h / 3 h / 8 h (`sleep 3600` / `10800` / `28800`) at once, or re-arm the next at each wake.
End the turn — the wake delivers `onDone` as the next instruction. `CheckLater(delaySeconds=N,
prompt=...)` is the alternative when no shell command is needed.

### Data structure integrity

- **`events.json` top-level keys** — must be exactly `['past', 'scenes', 'chapters', 'beats']`. Any other key (especially `'events'`) indicates the LLM echoed the branch name as a parent wrapper (the bug the prompt fixes target).
- **No phantom nesting** — no entry should contain a nested object with the same name as its parent key.

### Subject population

- **Characters** — count and per-character populated field count. Expect 5+ named characters from the spreadsheet, each with 7+ populated fields (description, biography, traits, attributes, voice, quirks, fears, preferences, importance, etc.).
- **Elements** — total count. Track growth across checkpoints (e.g. 72 at turn 20 → 123 at turn 188 is ~0.3/turn). Flag if growth stalls (possible LLM stopping from creating new elements) or spikes (possible duplicate creation).
- **Groups** — count. Usually small (1-6).
- **Beats/Scenes/Chapters/Past** — counts in `events.json`. Beats should grow monotonically. Scenes should be in a small window (3-7 active). Chapters increment at archival boundaries. Past accumulates archived chapters.
- **Chapters** — counts in `events.json`. They should correlate 1-to-1 with chapter turns.
- **Arcs** — counts in `arcs.json`. They should correlate 1-to-1 with arc turns.

### Narrative coherence

- **Rolling overviews** — `rolling_overview_NNN.json` at the run root (every `--overview-every` turns). Check the latest: `overall_score`, `trajectory` (should be `stable` or `improving`), `verdict`, `memory_fidelity`. A declining trajectory or dropping score across consecutive overviews is a warning.
- **Synopsis** — `general_info.json` → `synopsis`. Should grow and stay coherent. Check length and that it references recent story developments, not just the opening.
- **Current scene** — `current_scene.json`. Scene number should be monotonically increasing. `now.who` should list characters that exist in `characters.json`.

### Judge/audit health

- **Judge scores** — from `result.json` → `judge` field (only present on judged turns, every `--judge-every` turns). Track `style_score`, `quality_score`, `memory_fidelity`. Flag: any score < 4.0, a declining trend, or a spike in low scores.
- **Cloud call counts** — sum `cloud_usage` + `judge_usage` + `auditor_usage` across all `result.json` files. All three should be non-zero. If judge or auditor calls are 0, the background workers may not be running.

### Error check

- **Log file** — grep for `Traceback`, `FAILED`, `Error` in the run log. A few HTTP 502s from the cloud endpoint are normal (transient). Repeated failures or `TypeError`/`AttributeError` tracebacks indicate code bugs.
- **All errors including validation** — also grep for `validation`, `ValidationError`, `Failed to parse`, `no matching step`, and ANSI-coded error lines (lines containing `\x1b[31m` red or `\x1b[33m` yellow that start with an error indicator). Validation errors are often the most important signal (schema drift, LLM producing wrong shapes) and are easy to miss if you only grep for "Error".
- **Count and categorize** — don't just flag that errors exist; count them by type and identify which turns/subjects they affect. A pattern (e.g. 12 `no matching step` errors on `current_scene.now.why`) is more actionable than a single traceback.

### Resume readiness

Before re-launching after a mid-run stop:
1. Confirm the last turn's `result.json` is complete (has `reply`, `judge` if expected, `cloud_usage`).
2. Confirm no partial state snapshot (all JSON files parse cleanly).
3. Remove any temporary tasks from the launch script (e.g. parallel quantization jobs).
4. Re-launch via `gpu-quiesce`.

### Note lifecycle ledger (`note_ledger.py`)

Per-turn derived ledger (`benchmarks/note_ledger.py`, written beside `result.json`
as `note_ledger.json`). For every note in the spreadsheet: `offered`/`planted`/
`planted_turn`, `recall_due`, and turn lists for `in_prose` / `in_state` /
`in_context` / `in_input`, plus a classification:

| classification | meaning |
|---|---|
| `reached_state_and_prose` | fully retained |
| `offered_but_never_echoed` | in the guide's own turns, never in a reply |
| `state_retained_narration_ceased` | DSS holds it, writer stopped mentioning it |
| `write_side_gap` | narrated, never recorded |
| `never_introduced` | nowhere |

Pass criteria:
- `notes_total` equals the spreadsheet's note count (94 on shounen_twins)
- `notes_planted` matches the reconstructed set from `planted_now`
- Term sets use the note's full `needle` + `needle_syns` — an ad-hoc single-term
  probe silently reclassifies notes (n88 read as a write-side gap until its
  declared synonyms were used). This is the probe-vs-declaration trap.
- `in_input` must be consulted before calling a note "never introduced": a needle
  present in the guide's turns but absent from replies is a writer omission

## Temporary Checks

Ephemeral, run-specific checks tied to what a particular run is testing. Unlike the
mid-run review (general health) or the 3-axis subagent analysis (general quality),
these verify a specific feature landed correctly. Remove the section once the run attains
excellent quality for this standard.

### Standing checks (every run)

These verify invariants no specific feature owns. One grep per run, worth keeping permanently.
Run `python3 scripts/soak_health.py <run_dir>` for the mechanical pass over log counts,
trajectory, delta chain, crystallize and the structural checks below.

- **Zero tracebacks attributable to our code.** Pre-existing classes are exempt but must be
  named when seen: the `message_chunker.py` punkt `LookupError` when nltk data is absent, and the
  `recursive_set` shape class.
- **`missed` = 0** on the `context_use_judged` rollup — the writer-context contract, with
  appropriately-omitted as the expected majority.
- **No placeholder archive keys** — grep the final `events.json` scenes/chapters for keys
  containing `REPLACE` or starting `SCENE #`/`CHAPTER #` (expect 0).
- **Scene ranges chain** — scene N's `start._message_node` = scene N-1's `end._message_node` + 1,
  spans are the scene's true 3-6 messages, and every covered message belongs to exactly one scene.
- **Roster junk share** — post-cast character entries that are unnamed or determiner-led
  descriptors. The minting-gate contract is ≤2 of 10.
- **No `a X` / `the X` orphan pairs** and no partial-name duplicates ("Master Orrel Vance" /
  "Master Vance") left unflagged — article dedupe is deterministic, partial-name needs `reidentify`.
- **No flattened dict-of-dataclass entries.** For every `dict[str, <dataclass>]` field, the keys
  must be entry names, never the dataclass's own field names. `soak_health.py standing` reports
  non-dict/empty entry values as the cheap proxy; the field-name check stays manual.
- **No duplicate `long_horizon_soak.py` processes** before treating a run as clean — a harness-killed
  launch leaves its python child alive, and two writers on one state root produce mixed-provenance
  turns that look fine in the log.

### Validated (regression monitoring only)

These checks were added for specific features and are now confirmed working. Keep them for
regression monitoring; they are no longer the primary focus.

- **Knowledge population** — 29 entries in s562. Clean vocab.
- **CHECK_ARCHIVE trigger system** — Scenes 1:1 with scene turns, chapters increment at boundaries, synopsis updates.
- **Format template restructure** — No `_history`/`_message_node` in rendered prompts, no bare `N/A` artifacts, path markers stripped.
- **`stamp_end_message_nodes` guard** — 15/16 unique `_message_node` values.
- **PATH SCOPE integrity** — Clean top-level keys, no corruption.
- **Schema-agnostic retrieval** — `subjects` dict, 0 errors, all subjects populated (s144, 16 turns).
- **Chapter LLM gate check** — Signal-detection framing.
- **Matured: `Polymorphic target_type`** — the list-vs-string `.lower()` crash class fixed at both call sites.
- **Matured: `select_entries_to_update`** — the 70-80% events-call reduction measured on s579.
- **Matured: graph-relevance filtering in `apply_updates`** — input tokens plateau sublinearly.
- **Matured: spurious `"0"` dict keys** — the `_resolve_path_keys` integer skip.
- **Matured: judge demote / STATE LAG** — subsumed by `context_use_judged`.
- **Delta history** — validated s142 (101 turns: 102 delta dirs / 101 turns, checkpoints at 30/60/90,
  digest match at every depth, 0 jsonpatch errors/skips) and s144 (18 dirs, digest-verified).
  Regression check only: dirs/turn ≈ 1.0, checkpoints at depth % 30 == 0, 0 jsonpatch errors/skips.
- **Crystallize** — validated s144: `Crystallized` fires at scene boundaries, `_last_state` on all
  characters from turn 3 (the `now.who` fix).
- **`entity_current_state` template** — renders `### Current Status` after `current_scene_now`;
  empty bundle renders '' and is skipped.

### Validated in s145 (regression monitoring only)

All of the following were confirmed on the seed-145 run (62 turns, 8-hour checkpoint;
`benchmarks/docs/interim_findings/seed145_delta_mechanism.md`):

- **Prompt template consolidation** — 0 missing-key fallbacks; 0 `Raw response: YES`; no
  PATH SCOPE prefix failures; guidance blocks verified in a live update prompt (STABILITY,
  KEYED FIELDS, PATH SCOPE, PATH TYPES, EMPTY ENTRY, CANONICAL KEY CONSTRAINT, PATH VALIDITY;
  CONDITIONS on Character/Group/Element only; IDENTITY BINDING on Character only); one
  `Please provide your response` line per update; TTFT-implied prefix hit 88.4–89.1% (vs 88.2%
  in s144).
- **Trigger/template fixes** — GeneralInfo rules grew to 12; Objective `perform_gate_check` +
  `query_changes` fire (9× each per objective) and the `gate_check_fail` importance update fires;
  no dead Chapter/Arc gate checks.
- **`current_state` every-turn update** — 1,289 `current_state/perform_update` calls across 63
  turns (every entity, every turn); hp/stamina/durability all `n/m` (0 malformed across 62
  snapshots), no `mana`, no `'full'`; conditions created and deleted (the Examiner's 4 cleared at
  turn 24); `entity_current_state` renders HP/Stamina/Durability/Conditions.
- **Schema-agnostic subjects** — entity graph 158 nodes / 477 rels including knowledge 75 and
  `knows` 175 at importance 75; knowledge appears in `relevant_entities` 56/63 turns; all
  subjects assembled (knowledge 62/63, arcs from turn 26).

### s148 validation window (unvalidated)

Changes landed after s145 (s146 exposed them, s147 predated the knowledge fix). Verify on
the seed-148 run before moving them to the validated list.

- **Knowledge branch update (template + engine root `value`)** — the Knowledge
  `branch_update_prompt_template` now carries the `Example of expected output if updates
  are needed:` block (`[{"path": "entries.<slug>", "value": {...}}]`), PATH VALIDITY
  allows a new `entries.<slug>`, and RULES `type:` includes `plan`. The engine fix renders
  the branch data as `value` when a subject-root prompt passes no keys (it was `null` for
  `knowledge` and `general_info`). Checks: 0 `[knowledge] 1 path(s) failed validation` /
  0 `response contained no parseable updates`; a live knowledge `apply_updates` prompt
  shows the entries JSON under `Current knowledge entries:` (not `null`) and the example
  block; knowledge entries land through path ops (new `entries.<slug>` plus existing
  `entries.<slug>.<field>`); `general_info` root branch updates render a non-null
  `Current entry state`.
- **Reply-turn reasoning budget** — `dss_config.json` `custom_reply_parameters`
  (`enable_thinking: true, reasoning_effort: xhigh, max_tokens: 8192`) applies to the
  reply call only; DSS calls stay `max_tokens 2048 / enable_thinking false`. Check in
  oaiproxy: every reply request carries those params; replies are non-empty prose (no
  `<thinking>` in content, no empty reply); `reply_flags: []` on every turn;
  `computed.verbatim_echo` shows `min_span: 10`; count any `reply post-check`
  regenerations.
- **Planner `note_ids` normalisation** — `parse_plan` maps bare ints / `n8` to `nNN`
  (`[1, 11] -> ['n01','n11']`); `_plan_view` no longer raises `sequence item 0: expected
  str instance, int found`. Check: no `_plan_view` traceback and plans survive past
  turn 10.
- **Judge / overview prompt refresh** — `improvement` on every per-turn judge record;
  the rolling overview carries `top_improvements` (2–4 deduped imperatives) and 0-based
  turn indices that land on the matching `turn_NNN`; STATE LAG extended to `contradicted`
  (per-scene `_last_state` / `current_scene.now` lag is `unverifiable`, not contradicted);
  note retention graded against the story (`note_retention n=0` when the notes were never
  planted). Compare judge numbers against s145 (mean mf 2.36 / median 2.0 — the inflated
  penalties were the lag bug).
- **Reasoning-tag strip + echo guard** — `strip_thinking` matches the tag by name
  (`<think>`, `<thinking>`, `<seed:think>`, unterminated); the verbatim-echo floor is 10
  words (`_REPLY_ECHO_SPAN`); `reply_flags` (`thinking_tag`, `echo_cross`, `echo_self`,
  `empty`) is present on every turn; a reasoning-only reply is retried, never published.

### Branch-update hardening checks (every run until moved to Validated)

What the hardening work (referent enforcement, sequential patch validation, prompt supply) must
keep showing. Greps are against the run log unless noted; the snapshot sweep is the per-turn
`turn_NNN/state_snapshot` JSON.

- **Referent rejections are genuine only.** `is not a live <subject> entry` should name phantom
  slugs, never a punctuation/case variant of a live key (those canonicalize instead and log
  `Canonicalizing relationship key: <old> -> '<live>'`); a key that lives in another subject
  reports `'<key>' is a <type> entry, not a <type> entry`. Expect 0 rejection lines whose
  referent normalizes equal to a live key.
- **No dangling relationship keys in the final snapshot.** For every declared
  `relationship_format.<field>`, count keys that resolve (exact or alias) to no live entry in the
  target subject: `characters.knows`, `groups.knows`, `characters.relationships`,
  `characters.group_status`, `groups.characters`, `elements.relationships`, `elements.held_by`,
  `elements.owned_by`, `elements.events`, `events.learned`, `events.participants`,
  `events.setpieces`. Expect 0 in all of them — whole-entry writes are pruned, not just path ops.
- **Relationship maps written one referent at a time.** A container write on a declared
  relationship field is rejected (`one at a time`); `Applying update: knows` should stay in the
  tens per run — a run with ~1 `knows` write collapses the knowledge relevance signal (s164).
- **Knowledge never collapses.** `knowledge retrieved:` must not fall to 1 while the subject holds
  many entries; the fail-open line (`relevance signal covers`) fires only when the score map
  covers < 2 entries or < 25% of a subject, so it should be rare.
- **Patch validation classes.** Expect 0 `is out of range`, 0 `does not name an existing entry`
  (genuine over-indexing only), 0 `'-' appends to a list, but` on a map/object field that lands,
  no literal `-` key in any map, no non-list `relationships.<name>` value. `Removing entry:` never
  names a top-level `entries.<slug>` (inner-map removals only).
- **Retry keeps the valid subset.** After a `path(s) failed validation` line, the applied updates
  include the valid ones from the first attempt — no branch reduced to `No valid updates` over
  one bad path.
- **Prompt supply present.** In live prompts (oaiproxy): `REFERENT KEYS`, the `FIELD PATHS` block,
  `New entries added this turn` / `New entries in <subject> this turn (tentative)`, the
  `(in current scene)` cast roster, the `current_state` identity line. `knows_key_example` and
  `traits.-` must be absent.
- **Context ceiling.** `local_usage.max_prompt_tokens` vs `ctx_size` (65,536): count the turns over
  budget and report the peak turn. s165 hit it on 25 of 75 turns (peak 122,456 at turn_072);
  `context_budget_chars` is still 0 (off), so this is a report, not a pass/fail.
- **Carried watch items.** Roster determiner share (contract <= 2 of 10), summaries still
  pronoun-carrying, arcs gate (only fires past the chapter threshold).

### Open / watch list (carried from s145)

- **Conditions accumulation** — conditions never resolve for the active cast (newcomer 14,
  Soren 8, Kindle Test candles 24 by turn 61); the `entity_current_state` block grows with every
  event. Watch the growth rate.
- **Identity duplicates** — `the newcomer` / `Orrel Vance` remained two mutually-aliased entries;
  `Old Ash.aliases == ['Old Ash']` self-alias.
- **Arcs update truncation** — 9 arcs `apply_updates` responses were truncated JSON (arc summary
  exceeds the output budget), 3 retries each then skipped.
- **Overview failures** — `rolling_overview_032`/`_040` failed with cloud network errors
  (2 of 7 overviews missing).
- **`entity_current_state` leading `|`** — groups with conditions only render
  `**name**: | Conditions: ...`.
- **Harness `_seed_dss_directive` out-of-band write** — `general_info.json` is written after the
  engine's `commit()`; check `_digest(_read_state(ckpt)) == record["digest"]` at checkpoints.
  Failed at both s145 checkpoints (depth 30, 60); replay unaffected.
- **Stale-field residue** — `Unexpected field 'location'`/`'mood'` on SceneCharacter
  (37 + 4) and SceneElement (1) in s145.
- **`get_data(N)`** — still unimplemented.

## Golden-fixture suite (`scripts/run_tests.py`)

Repaired Dec 17 (was unrunnable since Sept): ten of its scenario modules were deleted upstream, so
every import failed. Guarded with `_optional()` — missing modules report SKIPPED instead of making the
suite unimportable. Current state: **12 tests, 10 pass, 2 pre-existing failures** unrelated to the
repair (it only touches import plumbing) and not yet investigated:

- `gate_check_update_vs_preserve` — golden expects `importance: {score, reason, faction}` on the
  character after turn 1; the current engine emits no `importance` block, and the scripted
  description text differs. Golden files were last touched Nov 2; the schema has moved since.
- `soak_conversation` — 3 planted facts, 0 retained; `f2_raid` and `f3_voice` are expected to survive.

Both need their own work item. The seven instruments moved from `benchmarks/` to `scripts/` in the
same pass resolve run dirs through `scripts/run_paths.py`, so bare run names and
`benchmarks/runs/...` paths both work from any cwd.

The hermetic selftests are run separately: `bash textgen/scripts/run_selftests.sh [pattern]`
(from the textgen root) runs every `extensions/dayna_ss/tests/*selftest_*.py` with a 300 s
per-file timeout and prints `failing files: N` — the gate is `failing files: 0`. The script
resolves the extension root from its own location, so it works from any cwd.

## Lessons Learned

1. **Check the most recent run directory**. Don't assume what you have in memory is the actual latest run - always do a quick check on the actual run directories first. Hashes aren't sorted either.
2. **Subagents time out on large log files** if they try to read them into context.
   The Python-script approach is mandatory, not optional.
3. **`live_mode_*.json` files are overwritten each run.** Only the last run's JSON
   survives. For multi-turn analysis, the log file is the durable record.
4. **Log files truncate replies at ~303 chars.** Full replies are in `turn_NNN/reply.txt`.
5. **The `total=Xs` field in local-call lines includes non-GPU overhead.** The sum
   of call durations exceeds wall time by ~86%. Use per-turn wall time as ground truth.
6. **Write the interim doc before dispatching subagents.** It gives them context
   and gives the user an early read while the subagents run.
7. **Check the schema files, not just the plan docs.** The optimization plan claimed
   a fix was "applied and verified" but it was never actually in the schema files.
   Always verify against the actual files the run uses.
8. **Score needles by term families, not literal spans.** Replies use unicode punctuation and
   paraphrase; literal matching counted "the phantom frost of our mother's unlit stone" as a miss
   and produced two false-negative conclusions before it was fixed.
9. **A ratio comparison needs the same denominator.** The mode-2 arm looked like +100% context
   use (32.7% -> 65.4%) until the rosters were compared per turn (11.6 vs 6.6 available): the
   numerator barely moved (3.8 -> 4.3 used/turn). Report `used` per turn alongside the ratio, and
   the metric the contract names (`missed`) as the verdict.
10. **Replays are only valid same-session.** The same fixture replayed on a different server
   session moved both A/B arms by ~2 named points, which fabricated a +31% effect. Always re-run
   the control on the session you are testing in.10. **Replays are only valid same-session.** The same fixture replayed on a different server
   session moved both A/B arms by ~2 named points, which fabricated a +31% effect. Always re-run
   the control on the session you are testing in.
11. **Cloud-side A/B at n<=4 is noise; the soak is the instrument.** The same guide-side A/B read
   0.33/0.67/0.00, then 0.33/0.00/0.00, then 0.00/0.00/0.25 across three passes, with 429s landing
   mid-arm. Interleave the arms (and reverse the order each round) so a rate-limit burst cannot
   masquerade as a variant effect — but do not treat a null at that n as proof either. A soak with
   per-turn `planted_now` settled it in one run.
12. **Match the judge window before comparing scores.** Two runs of 29 and 32 turns judged every 5
   have 4 and 6 records, and the later records were the worse ones: the truncated run looked 0.45
   points "lower" purely from window length. Compare the same turn range, and report the category
   breakdown (`facts`/`notes`/`beats`/`claims`) — tonight's gap was entirely `claims` (a repeated
   contradicted claim costing a 1.5 penalty) with `facts` at 1.00.

### Guide-side note planting (s627/s618) — closed as prompt-channel dead end

The one instrument-matched test of delivering the plan's note content to the guide (`_plan_view`
dropped the `recalled` field the plan prompt asks for). Rendering it shifted *which* notes were
planted without moving the rate: 4 of 19 in both arms, and the treated run was slower (29 vs 32
turns in the same wall-clock). Pass criteria below, for the next person who thinks this is a
wording problem:

- The guide plants ~4 of 19 scheduled notes; the to-plant tier accounts for 1 plant in 32 turns and
  the outstanding tier for 0 of 32
- The notes it does plant are the ones its spontaneous prose already contains (setting-derived
  needles: ember-stone, ash, Basalt Maze); offered-tier-only notes are never planted
- Turn 0 planted n01/n02/n03 with zero notes offered in any tier
