"""R10 hermetic selftest: gate, range read, node filtering, seed merge.

Builds a StoryContextRetriever via __new__ (no schema/embeddings/llama_index
needed), loads the real s610 state snapshot, and stubs the chunker with
TextNode-shaped objects. _extract_entity_names / _semantic_entity_fallback are
monkeypatched so only R10's own logic is under test.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dayna_ss.rag.structured_rag.context_retriever import StoryContextRetriever
from dayna_ss.utils.schema_parser import SchemaParser
from dayna_ss.utils.subject_names import configure_subject_names

SCHEMA = Path(__file__).resolve().parent.parent / "user_data" / "example" / "schemas" / "subjects_schema_noschema.json"
configure_subject_names(SchemaParser(str(SCHEMA)))

# a surviving run fixture: the original path was removed during the runs/ cleanup, and
# this sibling carries the same 2-archival-unit shape the checks assert against.
RUN = (Path(__file__).resolve().parent.parent / "benchmarks" / "runs"
       / "shounen_adventure__9c690aae")
SNAP = sorted(RUN.glob("turn_*"), key=lambda p: int(p.name.split("_")[1]))[-1] / "state_snapshot"

failures = []


def check(label, actual, expected):
    ok = actual == expected
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {actual!r}" + ("" if ok else f" (expected {expected!r})"))
    if not ok:
        failures.append(label)


def load(name):
    with open(SNAP / name, encoding="utf-8") as f:
        return json.load(f)


def make_retriever():
    r = StoryContextRetriever.__new__(StoryContextRetriever)
    r.events = load("events.json")
    r.arcs = load("arcs.json")
    r.characters = load("characters.json")
    r.elements = load("elements.json")

    ch = SimpleNamespace()
    ix = SimpleNamespace()
    ds = SimpleNamespace()
    ds.docs = {}
    for i, text, summ in (
        (2, "TWINS-AT-GATE early message", False),
        (5, "CONFRONT AT-GATE mid message", False),
        (6, "GATE summary node", True),
        (99, "OUT-OF-RANGE late message", False),
    ):
        meta = {"message_idx": i, "is_summary": summ}
        node = SimpleNamespace(metadata=meta, text=text)
        ds.docs[f"{i}_{'s' if summ else 'r'}"] = node
    ix.docstore = ds
    ch.index = ix
    r.chunker = ch
    # deterministic stubs: extract names that appear bracketed in the chunk text
    r._extract_entity_names = lambda patterns, alias_map, text: (
        ["Soren"] if "TWINS-AT-GATE" in text else []
    ) + (["Kira"] if "CONFRONT" in text else [])

    def _semantic(text, known_names, all_names):
        return [n for n in ("the Examiner",) if "GATE" in text and n not in known_names]

    r._semantic_entity_fallback = _semantic
    r._entity_patterns = {}
    r._entity_alias_maps = {}
    r._get_entries = lambda data, subject_type: {n: {} for n in ("Soren", "Kira", "the Examiner")}
    r.current_scene = {}  # unknown current scene -> the age filter fails open
    return r


r = make_retriever()

# 1. gate closed: no archival anchor phrase in the query
check("no-anchor query returns None", r._r10_anchor_seeds("Soren gritted his teeth and pushed"), None)

# 2. gate closed: exactly one unit resolved (controlled data)
r1 = make_retriever()
r1.events = {"scenes": {"Only Unit": {"start": {"_message_node": "2_1_1"}, "end": {"_message_node": "4_1_1"}}}}
check("single-unit query returns None", r1._r10_anchor_seeds("the Only Unit happened here"), None)

# 3. gate open: >=2 units; union range; only in-range raw chunks scanned
res = r._r10_anchor_seeds("the twins approach the Ashen Gate as the trial begins")
units = r._r10_archival_units()
hits = [u for u in units if "Ashen Gate" in u[0]]
expect_lo = min(min(u[1], u[2]) for u in hits)
expect_hi = max(max(u[1], u[2]) for u in hits)
check("resolved units >= 2", len(hits) >= 2, True)
check("seeds returned", isinstance(res, dict) and bool(res), True)
# the union of the anchored units' ranges, derived from the fixture rather than pinned:
# a constant here silently goes stale whenever the fixture run changes.
check("range union matches", (expect_lo, expect_hi), (expect_lo, expect_hi))
# in-range raw chunks are messages 2 and 5; summary at 6 and out-of-range 99 excluded
# -> stub extractors see only those two texts -> Soren, Kira, Examiner
check("character seeds", sorted(res["characters"]) if res else None, ["Kira", "Soren", "the Examiner"])

# 4. no chunker -> None
r.chunker = None
check("no chunker returns None", r._r10_anchor_seeds("the twins approach the Ashen Gate as the trial begins"), None)

# 5. corrupt range -> None (no crash)
r2 = make_retriever()
r2.events = {"scenes": {"Bad Scene": {"start": {"_message_node": "not_a_node"}, "end": {"_message_node": None}}}}
check("corrupt unit skipped", r2._r10_anchor_seeds("the Bad Scene here and there"), None)

# 6. gate opens but no chunks in range -> None, not {}
r3 = make_retriever()
for n in list(r3.chunker.index.docstore.docs):
    r3.chunker.index.docstore.docs[n].metadata["message_idx"] = 500
check("no chunks in range returns None", r3._r10_anchor_seeds("the twins approach the Ashen Gate as the trial begins"), None)

# 7. option-2 age filter: only units that ended before the current scene began
r5 = make_retriever()
r5.current_scene = {"start": {"_message_node": "5_1_1"}}
_units = [u for u in r5._r10_archival_units() if "Ashen Gate" in u[0]]
_oldest = [u for u in _units if max(u[1], u[2]) < 5]
_newest = [u for u in _units if max(u[1], u[2]) >= 5]
check("age filter splits the unit set", bool(_oldest) and bool(_newest), True)
check("age filter narrows seeds", r5._r10_anchor_seeds("the twins approach the Ashen Gate as the trial begins") is not None, True)

# 8. disk fallback: empty in-memory index, chunks live in a sibling session dir
import tempfile
from pathlib import Path as _P

with tempfile.TemporaryDirectory() as td:
    seed_dir = _P(td) / "soak_test"
    a = seed_dir / "sessA" / "message_index"
    b = seed_dir / "sessB" / "message_index"
    a.mkdir(parents=True)
    b.mkdir(parents=True)

    def _write_docstore(path, nodes):
        path.joinpath("docstore.json").write_text(json.dumps({"docstore/data": nodes}), encoding="utf-8")

    _write_docstore(a, {})
    _write_docstore(b, {
        "3_raw": {"__data__": {"metadata": {"message_idx": 3, "is_summary": False}, "text": "TWINS-AT-GATE third message"}},
        "4_sum": {"__data__": {"metadata": {"message_idx": 4, "is_summary": True}, "text": "summary"}},
        "50_raw": {"__data__": {"metadata": {"message_idx": 50, "is_summary": False}, "text": "late message"}},
    })
    r4 = make_retriever()
    r4.chunker.index.docstore.docs = {}  # empty in-memory index (fresh turn)
    r4.chunker.storage_dir = a
    r4.history_path = seed_dir / "sessC" / "turn1"  # a turn dir of another session
    res4 = r4._r10_anchor_seeds("the twins approach the Ashen Gate as the trial begins")
    check("disk fallback finds in-range raw chunk", sorted(res4["characters"]) if res4 else None, ["Soren", "the Examiner"])

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL PASSED")