# Level-2 focus director: design, capture methodology, and replay A/B (Dec 3)

## What was built

`instr_mode` (engine + `--instr-mode 0|1|2`, `dss_config.json`): 0 = off (current soak default), 1 = the old 14-point response-plan prompt, 2 = **focus director** — one LLM call whose only job is naming what the reply should interweave:

- Input: scene recap + the relevance-ranked candidate roster (`retrieval_ctx.relevant_entities`, schema-agnostic, scores surfaced as `score N`) + the recently-used-imagery ring (anti-repeat) + the latest exchange.
- Output cap: at most four `- <thing>: <why it fits this moment>` beats + one `PACE/DIALOGUE:` line. No structure/length planning — the REMEMBER block already carries those guardrails.
- The generated block reaches the writer through the existing do_instr composition (INSTRUCTIONS TO FOLLOW + STEERING NOTES), so routing and telemetry are unchanged.

Rationale (from the turn-021 replay A/B): only explicit naming moved planted-needle mentions (0 → 2.6/5); soft rosters and position did not. Level 2 automates the naming per turn with the LLM choosing by narrative interest on top of the graph ranking.

## Capture methodology (three runs, one hazard)

| Run | Purpose | Outcome |
|---|---|---|
| `instr2cap` fork (15:24–15:59, seed 618 resume of an s618 copy) | first capture | **Router-bug window**: cloud calls were served by the local model. Turns 53/54 written with a polluted guide. Director/writer calls bypassed oaiproxy (routing scrambled). Block verified present on disk. |
| `instr2cap` continuation (16:35–17:10) | second attempt | Also inside the bug window for cloud; turns 55–58 written. |
| `instr2cap` continuation (21:35–22:10, router fixed) | **the capture used** | 4 complete turns (55–58) + 1 in-flight (59), clean 1:1 director→writer pairs in oaiproxy (~28s director, ~14s writer). |
| `mode0cap` fork (17:27–17:52, same s618 source, no instr-mode) | control | mode 0 confirmed (`do_instr=False, instr_mode=0`), 3 turns, used to validate the strip. |

Isolation: every resume wrote to its own copied run dir; `instr_mode` is in the run-identity hash so each arm got its own log file. One mistake: the first resume kept the seed-derived tee path, appending to the s618 run's log — corrected in later scripts (dedicated log names). Original run dirs untouched.

## The control was validated exactly, not assumed

The replay's `nodirective` arm (the captured request with the generated block removed) was validated against the real mode-0 fork's prompt: the do_instr=true composition differs from do_instr=false in three places (lead-in sentence, INSTRUCTIONS TO FOLLOW block, REMEMBER line wording), and after inverting all three, **the strip leaves zero differences outside the user-input paragraph** (which differs only because the mode-2 fork's turn 53 came from the router-bug window). Two strip bugs were found and fixed this way: a leftover lead-in and a `\S+` name regex that missed two-word names.

## Result (turn_058 fixture, n=8 × 2 runs, streaming, identical request)

| variant | named entities/reply | planted-needle hits | words | completion tok | s/call |
|---|---|---|---|---|---|
| level2 | 2.25 / 2.50 | 0.00 / 0.12 | 218 / 225 | 272 / 285 | 13 / 13 |
| nodirective (validated control) | 1.50 / 1.88 | 0.00 / 0.00 | 225 / 214 | 277 / 268 | 13 / 12 |
| **pooled (n=16)** | **2.38** | **0.06** | 222 | 279 | 13 |
| **pooled control (n=16)** | **1.69** | **0.00** | 219 | 272 | 13 |
| **delta** | **+0.69 (+41%)** | +0.06 | ≈0 | +7 (+3%) | 0 |

**Interpretation (corrected after checking the actual turn-058 reply, per user challenge):**

The real reply narrates the n01 needle in paraphrase — "the phantom frost of our mother's unlit stone blooming in my chest" — while the needle terms are `ember-stone / cracked stone / grey stone`, so `planted=0` counts a hit as a miss. It also obeys the directive almost beat-for-beat (the creature's weight as presence-in-the-dark, "Stay close," I whisper = the PACE/DIALOGUE line, the phantom chill) and **correctly drops** the two beats that don't fit a dark ambush (the tall boy, the Examiner).

So: (a) the +41% named effect is prompt-adherence — real, but "more named mentions" is not automatically desirable, since forcing the dropped beats would have hurt this scene; (b) the needle flatline is substantially a measurement artifact — the same paraphrase blindness already found in the s618 scorer review — and the judge's paraphrase-tolerant notes metric is the ground truth (0.75 / 0.4–0.5 at sampled turns). The retention problem the judge actually measures is recall of details established in *other* turns, which the s615 A/B already showed is not read-side retrieval. **This turn did not warrant mentioning more than it got** — the premise behind the enrichment push was weaker than presented.

## Why the needles didn't move — diagnosed

1. **The roster carries no ranking within the scene cast.** `_unified_entity_aggregation` seeds scene-present entities at `final_threshold` (75.0) and only grades traversal-extras below it, so the observed roster was eight entries all at exactly `score 75.0` — sorted output was insertion order. The director had no relevance signal to steer by.
2. **The roster was all-`character`** (no elements/groups that turn), so the stored props (ember-stone, ring-glass) weren't candidates at all.
3. **"Unused stored detail" is not in the director's input.** It sees the roster + what was recently used (as a negative). The signal it actually needs — which established high-importance entities have *not* surfaced recently — is the inverse of the anti-repeat list and is not currently exposed anywhere. That is the same signature the R0 replay measures as the write gap.

The director did reach beyond the roster as designed (it picked "mother's stone" / "the Phantom Chill" — the n01 needle family — from the system context in two of four turns), which is why the mechanism is worth keeping; the selection input is what needs enrichment.

## Enrichment probe (the identified next step, tested same night — negative)

Hypothesis: giving the director an explicit "NOT YET SURFACED" block (established, non-scene entities) would push its picks toward stored needles. Probe: `benchmarks/enrich_probe.py` derives that block from the turn-058 state snapshot (scene cast subtracted, importance-ranked, elements floor 20 / characters floor 60), appends it to the captured director prompt, regenerates the directive once, and replays the writer with it.

Two probe iterations (the first had a name-matching bug — entity keys vs cast names, e.g. `Kira` vs `Kira Hakari` — fixed with substring matching):

| arm | named | planted | notes |
|---|---|---|---|
| level2 + original directive | 2.40 | 0.00 | |
| level2 + unused-detail block | 2.40 | 0.20 | 1 hit in 5 — noise at n=5 |

**Negative, and the reason is structural, not tuning:** the derived block is dominated by the junk-entity family (`the thing`, `the predator`, `the creature's bulk`, `the creature above` — all importance 60) because those unnamed minted characters are not in the scene cast and rank above everything else. The ember-stone (importance 25) either sorts below the cap or is excluded as "scene-present" by cast extraction. So every ranking-based surface inherits the minting hygiene problem.

**Consequence for sequencing:** entity minting hygiene (the `reidentify` + gate work, 3.5) is a prerequisite for the director enrichment, and plausibly for `select_entries_to_update` and the roster ranking generally. The director mechanism itself is sound (named +41% at zero cost) and worth keeping; the selection input needs clean entities first.

## Next steps (revised order)

1. **3.5 entity hygiene first** (`reidentify` + minting gate) — it gates every ranking surface, now measured three times (roster, select filter, director candidates).
2. Then retry the director enrichment with clean entities, and fix the roster's flat 75.0 (surface graded traversal scores for cast entities, or tier the roster) so ranking input is real.
3. Two-arm soak (mode 0 vs 2, same fork) with R0 echo + judge notes as the end-to-end gate.

## Notes

- s618's overnight analysis is unaffected by the router bug (verified: zero cloud-model traffic in the s618 server log, and its judge verdicts parsed as real Gemini output).
- The turn-021 `ideal` arm remains the strongest single result in this series (explicit checklist: +2.6 planted needles). Level 2 is the automated version of it; the gap between the two is the enrichment items above.
- Commits pending on gpg-agent: the instr_mode feature (engine + harness + config), its hermetic selftest, and the replay strip fix.
## Correction: cross-session replays are NOT comparable (Dec 4)

Re-running the **same fixtures** against a fresh MeroMero server session gave materially different absolute levels. At the turn053b authored moment: level2 (v1) measured 5.67/4.67 in the earlier session and **3.17/2.83** in the later one; the nodirective control measured 4.33/4.00 then **3.17/2.83**. The real on-disk replies for the same three forks: control **4/4**, v1 **4/3**, tier **2/2**.

So the retraction covers this doc's turn-058 +41%/+6% numbers as well: at the authored moment there is **no measurable director benefit** (v1 == control in-session; real replies 4/3 vs 4/4), and the tier framing is slightly worse (2.83/2.67, 2/2) because the `[obvious]` tag legitimises scene-atmosphere picks that displace established detail. **Server-session identity shifts absolute replay levels by ~2 named entities — only same-session pairs are valid.** `instr_focus` now defaults to `none` (the original level-2 prompt) in code and `dss_config.json`; tier/prose/both stay selectable, and the tier tags remain the right instrument once the director has a clean ranking signal (entity hygiene) to classify against.
