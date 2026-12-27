# benchmarks/examples

Trimmed copies of real run artifacts, committed so `tests/selftest_*.py` runs on a clean
checkout (CI). `benchmarks/runs/` and `benchmarks/spreadsheets/` are untracked and hold the
full multi-hundred-megabyte runs; tests resolve through `tests/example_fixtures.py`
(`run_dir(name)` prefers `benchmarks/runs/<name>` when it is present, `example_sheet()` is the
committed spreadsheet).

| path | what | used by |
|---|---|---|
| `shounen_twins.json` | the long-horizon spreadsheet | beat_attribution, computed_overview, judge_cards_e2e, note_ledger, outstanding_notes, unused_detail |
| `runs/shounen_adventure__56b797bb/turn_031,039/state_snapshot/characters.json` | the Old Ash / Orrel duplicate pair and the description-scan roster | post_mint_gate, description_scan |
| `runs/shounen_adventure__9c690aae/turn_052/state_snapshot/{arcs,characters,elements,events,groups}.json` | a 2-archival-unit snapshot with real alias misuse | alias_guard, context_delta, r10 |
| `runs/shounen_adventure__b7c4cbc8/turn_000..031/{reply.txt,state_snapshot/current_scene.json}` | 32 turns of replies and scene headers | computed_overview, scene_prefix |

`selftest_note_ledger.py`'s recorded-run replay still needs the whole 86-turn run in
`benchmarks/runs/` and skips when it is absent.
