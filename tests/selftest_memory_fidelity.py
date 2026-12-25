"""Hermetic checks for the memory-fidelity v2 judge: prompts render, scoring safeguards hold, state renders fully."""
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import long_horizon_soak as m

SHEET = m.load_spreadsheet(Path(__file__).resolve().parent.parent / "benchmarks" / "spreadsheets" / "cozy_mystery.json")
notes = [n for n in SHEET["notes"] if (n.get("needle") or "").strip() and n.get("type") != "style_hold"][:3]
beats = SHEET.get("dss_beats", [])[:2]
failures = []
def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond: failures.append(label)

# ---- synthetic story where the first two notes' needles appear early and the third appears just now
hist = [[f"user {i}", f"reply {i}"] for i in range(12)]
hist[1] = ["u1", f"She mentioned {notes[0]['needle']} quietly."]
hist[2] = ["u2", f"Later, {notes[1]['needle']} came up again."]
hist[11] = ["u11", f"Suddenly {notes[2]['needle']} mattered."]
key = m.memory_answer_key(SHEET, hist, grace=3, in_beat_ids={notes[0]["id"]})
ids = [n["id"] for n in key["notes"]]
check(notes[0]["id"] in ids and notes[1]["id"] in ids, "old planted notes are in the answer key")
check(notes[2]["id"] in key["pending_notes"] and notes[2]["id"] not in ids, "a note planted this turn is pending, not scored")
check(key["notes"][0]["in_beat"] is True, "in_beat flag carried")

# ---- prompts render with no stray format braces
state_dir = Path(tempfile.mkdtemp())
(state_dir / "characters.json").write_text(json.dumps({"entries": {"Mara": {"role": "baker", "secret": notes[0]["needle"]}}}))
(state_dir / "knowledge.json").write_text(json.dumps({"entries": {"vestry key": {"known_by": ["Mara"]}}}))
(state_dir / "entity_graph.json").write_text("{}")
summary = m.render_memory_summary(state_dir)
check("== knowledge ==" in summary and "vestry key" in summary, "knowledge.json is rendered (was invisible before)")
check("entity_graph" not in summary, "non-subject json is not rendered")
msgs = m.build_judge_messages(SHEET, [notes[0]], [], hist[-12:], summary, hist[-1][1], memory_key=key)
sysmsg, usr = msgs[0]["content"], msgs[1]["content"]
check("{name" not in sysmsg and "{anchors" not in sysmsg and "{dss" not in sysmsg, "judge system prompt fully formatted")
check("memory_fidelity\": 0-5" not in sysmsg and "MEMORY FIDELITY — VERIFY" in sysmsg, "judge no longer asked for a memory number")
check(usr.index("MEMORY ANSWER KEY") < usr.index("TRANSCRIPT WINDOW") < usr.index("private memory of the story"), "order: answer key -> transcript -> state last")
ov = m.build_final_overview_messages(SHEET, notes, hist, [{"turn": 9, "memory_fidelity": 4.0, "memory_breakdown": {"failures": []}}], summary,
                                     memory_key=key, ledger_text=m.memory_ledger([{"turn": 9, "memory_fidelity": 4.0}]))
check("{name" not in ov[0]["content"] and "MEMORY LEDGER" in ov[1]["content"], "overview prompt formatted and carries ledger")

# ---- scoring safeguards
state = "Mara baker. " + " ".join(n["needle"] for n in notes[:2]) + " The vestry key is held by Mara. Dex went to the cellar with the ledger."
def facts(n, status="retained", quote="vestry key is held by Mara"):
    return [{"fact": f"fact {i}", "basis": "implicit" if i % 2 else "explicit", "importance": "high",
             "source": "She mentioned quietly", "state_quote": quote, "status": status} for i in range(n)]
window = "She mentioned " + notes[0]["needle"] + " quietly. Dex went to the cellar with the ledger."
NEEDLE = {n["id"]: n["needle"] for n in SHEET["notes"]}
nr = [{"id": n["id"], "state_quote": NEEDLE[n["id"]], "status": "retained"} for n in key["notes"]]
good = {"story_facts": facts(6), "note_retention": nr, "beat_checks": [], "state_claims": []}
sc, bd = m.score_memory_checks(good, key, state, window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(sc == 5.0, f"all retained with verified quotes -> 5.0 (got {sc})")
bad = json.loads(json.dumps(good)); 
for f in bad["story_facts"]: f["state_quote"] = "completely fabricated quotation never present anywhere"
sc2, bd2 = m.score_memory_checks(bad, key, state, window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(sc2 < sc, f"fabricated quotes are demoted (got {sc2})")
nn = json.loads(json.dumps(good)); nn["note_retention"][0]["state_quote"] = "vestry key is held by Mara"
sc3, bd3 = m.score_memory_checks(nn, key, "Mara baker. vestry key is held by Mara.", window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(any(f.startswith("needle_absent") for f in bd3["flags"]), "retained note whose needle is absent from the state is flagged and demoted")
inv = json.loads(json.dumps(good)); inv["story_facts"][0]["source"] = "words that never occurred in this story at all"
sc4, bd4 = m.score_memory_checks(inv, key, state, window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(bd4["categories"]["facts"]["n"] == 5, "a fact whose source is not in the story is dropped")
thin = {"story_facts": facts(2), "note_retention": [], "beat_checks": [], "state_claims": []}
sc5, _ = m.score_memory_checks(thin, key, state, window)
check(sc5 == 4.5, f"fewer than 6 checked items cannot reach 5 (got {sc5})")
con = json.loads(json.dumps(good)); con["state_claims"] = [{"claim": "Dex is upstairs", "path": "characters/Dex", "source": "Dex went to the cellar with the ledger", "status": "contradicted"}]
sc6, bd6 = m.score_memory_checks(con, key, state, window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(sc6 == 4.5 and bd6["claims"]["contradicted"] == 1, f"a sourced contradiction costs 0.5 (got {sc6})")
unsrc = json.loads(json.dumps(good)); unsrc["state_claims"] = [{"claim": "x", "path": "p", "source": "", "status": "contradicted"}]
sc7, bd7 = m.score_memory_checks(unsrc, key, state, window, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(sc7 == 5.0 and bd7["claims"]["contradicted"] == 0, "an unsourced contradiction is ignored")
miss = {"story_facts": facts(6, "missing", ""), "note_retention": [{"id": n["id"], "status": "missing", "looked_in": "all"} for n in key["notes"]], "beat_checks": [], "state_claims": []}
sc8, _ = m.score_memory_checks(miss, key, state, window)
check(sc8 == 0.0, f"everything missing -> 0 (got {sc8})")
sc9, _ = m.score_memory_checks(good, key, state, window, wrong_character=True, notes_by_id={n["id"]: n for n in SHEET["notes"]})
check(sc9 == 2.0, "wrong_character caps at 2")
check(m.score_memory_checks(None, key, state, window)[0] is None, "missing memory_checks -> None")

# ---- _run_judge end to end with a canned judge
class FakeJudge:
    model = "fake"
    def json_complete(self, msgs, **kw):
        return {"style_score": 3.5, "quality_score": 3.5, "memory_fidelity": 5.0, "notes": [], "abort": False, "summary": "x",
                "memory_checks": json.loads(json.dumps(good)), "wrong_character": False}
run = object.__new__(m.SoakRun)
tmp = Path(tempfile.mkdtemp()); (tmp / "turn_011").mkdir()
run.spreadsheet = SHEET; run.history = hist; run.run_dir = tmp; run.judge = FakeJudge()
run.args = SimpleNamespace(judge_window=12, memory_grace=3, synthetic_chat=False)
run._planted_note_ids = lambda: {n["id"] for n in SHEET["notes"]}
res = run._run_judge(11, [], hist[-1][1], state_dir, window=hist[-12:], planted={n["id"] for n in SHEET["notes"]}, full_history=hist)
check(isinstance(res, dict) and "error" not in res and isinstance(res["memory_fidelity"], float) and "memory_breakdown" in res, f"_run_judge returns a computed score (got {res.get('memory_fidelity')})")
class BadJudge(FakeJudge):
    def json_complete(self, msgs, **kw): return {"style_score": 3, "quality_score": 3, "memory_fidelity": 5.0}
run.judge = BadJudge()
res = run._run_judge(11, [], hist[-1][1], state_dir, window=hist[-12:], full_history=hist)
check("error" in res, "a judge that ignores the checklist and writes its own number is rejected, not trusted")
# ---- beat scope: an entity that never entered the story is not charged to DSS
b_name = {"id": "zz-name", "turn": 2, "expect": {"name": notes[0]["needle"]}}
b_absent = {"id": "zz-absent", "turn": 2, "expect": {"name": "Zzyzx the Never-Mentioned"}}
b_contains = {"id": "zz-contains", "turn": 2, "expect": {"contains": {"zzyzx": "never"}}}
sheet2 = dict(SHEET, dss_beats=[b_name, b_absent, b_contains])
key2 = m.memory_answer_key(sheet2, hist, grace=3)
got = {b["id"] for b in key2["beats"]}
check("zz-name" in got, "a beat whose entity appeared is judged")
check("zz-absent" not in got, "a beat whose entity never appeared is excluded (name shape)")
check("zz-contains" not in got, "a beat whose entity never appeared is excluded (contains shape)")

# ---- deterministic pre-check returns 'unassessable' for a never-appeared entity
import tempfile
sd2 = Path(tempfile.mkdtemp())
(sd2 / "characters.json").write_text(json.dumps({"entries": {}}))
pre = m.beat_precheck(b_absent, sd2, hist)
check(pre and pre.get("status") == "unassessable", "pre-check marks a never-appeared entity unassessable")

# ---- guide note tiers are mutually exclusive and story-aware
nt = SHEET["notes"][0]
nt2 = dict(SHEET["notes"][1])
notes3 = [nt, nt2]
plant_t0 = []
cont_t0 = m.notes_continuity_at(notes3, 3, hist)
cont0 = {n["id"] for n in cont_t0}
plant0 = {n["id"] for n in m.notes_to_plant_at(notes3, 3, hist)}
check(not (plant0 & cont0), "to-plant and continuity never share a note")
hist_seen = hist + [["u-late", f"{notes3[0]['needle']} shows up late."]]
plant_after = {n["id"] for n in m.notes_to_plant_at(notes3, 3, hist_seen)}
check(notes3[0]["id"] not in plant_after, "a note already in the story is never queued to plant")
cont_after = {n["id"] for n in m.notes_continuity_at(notes3, 3, hist_seen)}
check(notes3[0]["id"] in cont_after, "a note in the story lands in continuity instead")
plant_now = m.notes_to_plant_at(notes3, 3, hist)
msgs2 = m.build_guide_messages(SHEET, plant_now, list(cont_t0), hist[-8:], "explicit", "")
usr2 = msgs2[1]["content"]
if plant_now:
    check("Notes to introduce THIS turn" in usr2, "guide prompt renders the planting tier")
else:
    check("No new outline notes are due this turn" in usr2, "guide prompt states when no notes are due")
plant_forced = [dict(notes3[1], plant={"turn": 3})]
usr3 = m.build_guide_messages(SHEET, plant_forced, [], hist[-8:], "explicit", "")[1]["content"]
check("Notes to introduce THIS turn" in usr3 and notes3[1]["id"] in usr3, "guide prompt renders a due note in the planting tier")
check("do NOT re-introduce" in usr2, "guide prompt renders the continuity tier")
# the planting gate is strict: a broad synonym must not make a note look planted
broad = dict(notes3[1], needle="soot-stained ledger", needle_syns=["the ledger"])
hist_broad = hist + [["u-x", "a heavy leather-bound ledger sits in the crate, and the ledger grows heavy."]]
check(not m.note_in_story(broad, hist_broad), "planting gate ignores a generic synonym match")
check(m.note_in_story(broad, hist_broad, use_syns=True), "recall probe still accepts a synonym match")
check(m.note_in_story(broad, hist_broad + [["u-y", "the soot-stained ledger changes hands."]]), "planting gate accepts the primary needle")

# ---- a delta-only turn dir (full copies pruned by the delta store) still renders its state
from utils import history_delta
hist_root = Path(tempfile.mkdtemp())
anchor = hist_root / "aaaa0000"
child = hist_root / "bbbb0000"
anchor.mkdir(); child.mkdir()
(anchor / "characters.json").write_text(json.dumps(
    {"entries": {"Mara": {"role": "baker", "secret": notes[0]["needle"]}}}))
(anchor / "delta.json").write_text(json.dumps(
    {"parent": None, "depth": 0, "checkpoint": True, "subjects": ["characters"],
     "digest": "", "patch": [], "order": {}}))
(child / "characters.json").write_text(json.dumps(
    {"entries": {"Mara": {"role": "baker", "secret": notes[0]["needle"]},
                 "Ivo": {"role": "clerk", "secret": "brass token"}}}))
history_delta.commit(child, anchor, checkpoint_interval=30)
(child / "characters.json").unlink()   # what prune() does to a non-checkpoint turn
pruned = m.render_memory_summary(child)
check("== characters ==\n" in pruned and "Mara" in pruned and "Ivo" in pruned,
      "a pruned delta-only turn dir replays its state instead of rendering EMPTY")
check("Mara" in m.render_memory_names(child), "memory names render from a pruned delta-only dir")
check("characters" in m._state_entries(child) and "delta" not in m._state_entries(child),
      "entry lookup replays a pruned dir and skips the delta record")
check(m.probe_needles([notes[0]], child)[notes[0]["id"]]["present"],
      "needle probe replays a pruned delta-only dir")
check(("characters", "Ivo") in m.build_entity_index(child), "entity index replays a pruned delta-only dir")
orphan = hist_root / "cccc0000"; orphan.mkdir()
(orphan / "delta.json").write_text(json.dumps(
    {"parent": "missing", "depth": 5, "checkpoint": False, "subjects": ["characters"],
     "digest": "", "patch": [], "order": {}}))
check("(EMPTY" in m.render_memory_summary(orphan), "an un-replayable delta dir renders EMPTY without raising")

print("\nFAILED:" if failures else "\nALL PASSED", failures or "")
sys.exit(1 if failures else 0)
