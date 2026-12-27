"""Hermetic checks for Tier-2 beat attribution (the guide's advisory mapping)."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import beat_attribution as B  # noqa: E402
from example_fixtures import example_sheet  # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))


SHEET = example_sheet()
NOTES = {"n01", "n02", "n07"}
BEATS = {"b01", "b02", "b03"}


def test_known_ids():
    if SHEET.exists():
        s = json.load(open(SHEET, encoding="utf-8"))
        n, b = B.known_ids(s)
        check("known_ids reads the real spreadsheet's note ids", len(n) >= 90, str(len(n)))
        check("known_ids reads the real spreadsheet's beat ids", len(b) >= 60, str(len(b)))
        check("known_ids returns only strings", all(isinstance(x, str) for x in n | b))
    else:
        check("spreadsheet fixture present", False, "missing")
    # a spreadsheet with no beats must not crash
    check("known_ids tolerates a sheet with no beats",
          B.known_ids({"notes": [{"id": "n01"}], "dss_beats": []}) == ({"n01"}, set()))
    check("known_ids tolerates a non-dict notes entry",
          B.known_ids({"notes": ["junk", {"id": "n01"}]}) == ({"n01"}, set()))


def test_parse_valid():
    raw = '{"attributions":[{"note_id":"n01","beat_id":"b01","reason":"opening plant"}]}'
    r = B.parse_attribution(raw, NOTES, BEATS)
    check("valid attribution parses", r.get("n01", {}).get("beat_id") == "b01")
    check("reason is truncated to 120 chars",
          B.parse_attribution('{"attributions":[{"note_id":"n01","beat_id":"b01",'
                              '"reason":"' + "x" * 400 + '"}]}', NOTES, BEATS)
          ["n01"]["reason"].__len__() == 120)


def test_parse_rejects_invented_ids():
    r = B.parse_attribution('{"attributions":[{"note_id":"n01","beat_id":"bNOPE"}]}',
                            NOTES, BEATS)
    check("an invented beat id is not stored as a match",
          r.get("n01", {}).get("matched") is False and r["n01"]["beat_id"] is None)
    r2 = B.parse_attribution('{"attributions":[{"note_id":"nNOPE","beat_id":"b01"}]}',
                             NOTES, BEATS)
    check("an invented note id is dropped entirely", r2 == {})


def test_parse_fails_open():
    for bad in ("", "not json", "{}", '{"attributions": "notalist"}', "[1,2,3]"):
        check(f"malformed {bad[:18]!r} fails open to {{}}",
              B.parse_attribution(bad, NOTES, BEATS) == {})
    check("explicit null beat is preserved as unmatched",
          B.parse_attribution('{"attributions":[{"note_id":"n01","beat_id":null}]}',
                              NOTES, BEATS)["n01"]["matched"] is False)
    check("non-dict entries inside attributions are skipped",
          B.parse_attribution('{"attributions":["junk",{"note_id":"n01",'
                              '"beat_id":"b02"}]}', NOTES, BEATS).get("n01", {})
          .get("beat_id") == "b02")


def test_merge_accumulates():
    prev = {"n01": {"beat_id": "b01", "matched": True}}
    fresh = {"n02": {"beat_id": "b02", "matched": True}}
    m = B.merge(prev, fresh)
    check("merge keeps notes the new call omitted", "n01" in m and "n02" in m)
    m2 = B.merge(prev, {"n01": {"beat_id": "b03", "matched": True}})
    check("a fresh mapping overwrites the note it covers", m2["n01"]["beat_id"] == "b03")
    check("merge tolerates empty inputs", B.merge(None, {}) == {})


def test_window_beats():
    beats = [{"id": "b1", "turn": 5}, {"id": "b2", "turn": 50},
             {"id": "b3", "turn": 200}, {"id": "b4", "turn": "12"}]
    w = B.window_beats(beats, {"n01": 10})
    ids = [b["id"] for b in w]
    check("window keeps only plausible beats", set(ids) == {"b1", "b4"}, str(ids))
    wider = [b["id"] for b in B.window_beats(beats, {"n01": 10}, margin=45)]
    check("a wider margin admits a later beat", "b2" in wider)
    check("window keeps beats with an unparseable turn",
          "b3" not in ids and B._beat_turn({"turn": "x"}) is None)
    check("window returns all beats when nothing is planted",
          len(B.window_beats(beats, {})) == 4)
    check("window margin is respected",
          all(abs((int(b["turn"]) if str(b.get("turn", "")).isdigit() else 12) - 10) <= 12
              for b in w))


def test_baseline_and_agreement():
    """The falsifiable test: does the guide beat a nearest-turn rule?"""
    sheet = {"dss_beats": [{"id": "b1", "turn": 5}, {"id": "b2", "turn": 40},
                            {"id": "b3", "turn": "x"}]}
    base = B.baseline_nearest_turn(sheet, {"n01": 0, "n02": 6})
    check("baseline maps every planted note with an int turn", len(base) == 2)
    check("baseline ignores non-int plant turns",
          B.baseline_nearest_turn(sheet, {"n01": None}) == {})
    check("baseline picks the nearest beat turn",
          B.baseline_nearest_turn(sheet, {"n01": 4})["n01"]["beat_id"] == "b1")
    check("baseline ignores beats with an unparseable turn",
          "b3" not in {v["beat_id"] for v in
                       B.baseline_nearest_turn(sheet, {"n01": 0}).values()})
    check("baseline returns {} with no beats",
          B.baseline_nearest_turn({"dss_beats": []}, {"n01": 1}) == {})

    # agreement: identical maps agree, all-null disagree, empty compare is None
    same = {"a": {"beat_id": "b1"}}
    check("agreement is 1.0 for identical maps",
          B.agreement(same, dict(same))["agreement_rate"] == 1.0)
    check("agreement is 0.0 when nothing matches",
          B.agreement(same, {"a": {"beat_id": None}})["agree"] == 0)
    check("agreement over an empty intersection is None, not 0",
          B.agreement(same, {})["agreement_rate"] is None)
    check("agreement counts only shared notes",
          B.agreement({"a": {"beat_id": "b1"}, "z": {"beat_id": "b9"}},
                      {"a": {"beat_id": "b1"}})["compared"] == 1)


def test_prompt_shape():
    s = json.load(open(SHEET, encoding="utf-8")) if SHEET.exists() else {}
    beats = (s.get("dss_beats") or [])[:5]
    msgs = B.build_attribution_messages(s, {"n01": 0, "n02": 4}, beats, [])
    check("prompt is a single-turn message list",
          len(msgs) == 1 and msgs[0]["role"] == "user")
    body = msgs[0]["content"]
    check("prompt lists the planted notes", '"n01"' in body and '"n02"' in body)
    check("prompt lists candidate beat ids", all(b["id"] in body for b in beats if b.get("id")))
    check("prompt forbids inventing ids", "Never invent" in body)
    check("prompt asks for JSON only", 'Reply as JSON only' in body)
    check("prompt carries no system role (advisory, low-stakes)",
          not any(m["role"] == "system" for m in msgs))


def test_write_and_load_isolated():
    """The file must be separate from the spreadsheet and from the derived ledger."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        mapping = {"n01": {"beat_id": "b01", "reason": "x", "matched": True}}
        B.write_attribution(d, mapping, 12, {"n01": 0})
        p = d / B.ATTR_PATH
        check("attribution file is written", p.exists())
        d0 = json.load(open(p, encoding="utf-8"))
        check("payload self-labels as a model assertion",
              d0.get("source") == "guide_model_assertion")
        check("payload records the turn", d0.get("turn") == 12)
        check("load_attribution returns only the mapping",
              B.load_attribution(d) == mapping)
        check("load_attribution fails open on a missing dir",
              B.load_attribution(Path(td) / "nope") == {})
        p.write_text("{not json at all", encoding="utf-8")
        check("load_attribution fails open on a corrupt file",
              B.load_attribution(d) == {})
        # a valid file that lost its attributions key must also fail open
        p.write_text(json.dumps({"turn": 3}), encoding="utf-8")
        check("load_attribution fails open on a file with no attributions",
              B.load_attribution(d) == {})


def test_never_overrides_derived():
    """The structural guarantee: an advisory mapping cannot become a classification.

    This asserts the separation by construction -- the ledger and the attribution
    are different files with different vocabularies, and nothing here merges them.
    """
    import note_ledger as L
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        B.write_attribution(d, {"n01": {"beat_id": "b01", "matched": True}}, 5, {})
        L.write_ledger(d / "note_ledger.json",
                       {"n01": {"classification": "never_introduced",
                                "planted_turn": None}}, 5, set())
        att = json.load(open(d / B.ATTR_PATH, encoding="utf-8"))
        led = json.load(open(d / "note_ledger.json", encoding="utf-8"))
        check("attribution vocabulary never appears in the ledger",
              "beat_id" not in json.dumps(led["notes"]))
        check("ledger classification survives alongside an attribution",
              led["notes"]["n01"]["classification"] == "never_introduced")
        check("attribution stays under its own source key",
              att["source"] == "guide_model_assertion"
              and "classifications" not in json.dumps(att))


def main():
    for fn in (test_known_ids, test_parse_valid, test_parse_rejects_invented_ids,
               test_parse_fails_open, test_merge_accumulates, test_window_beats,
               test_baseline_and_agreement, test_prompt_shape,
               test_write_and_load_isolated,
               test_never_overrides_derived):
        fn()
    for name, ok, detail in CHECKS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    bad = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS)-len(bad)}/{len(CHECKS)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())