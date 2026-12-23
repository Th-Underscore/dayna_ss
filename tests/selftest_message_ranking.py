"""Hermetic checks for message ranking in StoryContextRetriever.

The retrieved-lines section must surface EARLIER story lines: messages already in the
recent-dialogue window are excluded (they are rendered verbatim in the prompt), and the
remaining candidates are ranked by similarity, one entry per message with the summary
node preferred.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "agents", ROOT.parent):
    sys.path.insert(0, str(p))

from dayna_ss.rag.structured_rag.context_retriever import StoryContextRetriever  # noqa: E402

FAILS = []


def chk(label, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(label)


class FakeChunker:
    """Returns a fixed candidate list regardless of the query."""

    def __init__(self, rows):
        self.rows = rows

    def query_similar(self, query, n_results=5):
        rows = self.rows[:n_results]
        return {
            "ids": [str(i) for i in range(len(rows))],
            "documents": [r[0] for r in rows],
            "metadatas": [r[1] for r in rows],
            "distances": [r[2] for r in rows],
        }


def _retriever(rows):
    r = StoryContextRetriever.__new__(StoryContextRetriever)
    r.chunker = FakeChunker(rows)
    return r


ROWS = [
    ("newest in window", {"message_idx": 29, "is_summary": True}, 0.59),
    ("window raw", {"message_idx": 28, "is_summary": False}, 0.58),
    ("older high", {"message_idx": 5, "is_summary": True}, 0.55),
    ("older low", {"message_idx": 6, "is_summary": True}, 0.42),
    ("older summary", {"message_idx": 9, "is_summary": True}, 0.30),
    ("older raw same idx", {"message_idx": 9, "is_summary": False}, 0.52),
]
r = _retriever(ROWS)

# --- window parsing
chk("window indices parse from the §N§ labels",
    r._window_indices(["§29§ Kira: x", "§28§ Soren: y"]) == {28, 29})
chk("empty window list yields an empty set", r._window_indices([]) == set())
chk("None window yields an empty set", r._window_indices(None) == set())

# --- window exclusion + similarity ranking
docs, metas, scores = r.query_messages("q", n_results=5, exclude_idxs={28, 29})
idxs = [m.get("message_idx") for m in metas]
chk("window messages are excluded", 28 not in idxs and 29 not in idxs, str(idxs))
chk("remaining candidates are ranked by similarity",
    idxs[:2] == [5, 6] and scores[:2] == [0.55, 0.42], f"{idxs} {scores}")
chk("summary node wins for its message_idx",
    "older summary" in docs and "older raw same idx" not in docs, str(docs))

# --- no window: similarity order preserved (was newest-first before)
docs_nw, metas_nw, scores_nw = r.query_messages("q", n_results=3)
chk("without a window the top hits are the most similar",
    [m.get("message_idx") for m in metas_nw] == [29, 28, 5], str([m.get("message_idx") for m in metas_nw]))

# --- everything in the window -> nothing retrieved
docs_e, metas_e, _ = r.query_messages("q", n_results=5, exclude_idxs={5, 6, 9, 28, 29})
chk("all-window candidates yield an empty result", docs_e == [] and metas_e == [])

# --- fan-out pools anchors and applies the same exclusion/ranking
msgs, meta = r._fanout_query_messages(["anchor a", "anchor b"], n_results=2, exclude_idxs={28, 29})
chk("fan-out returns the top two by similarity across anchors",
    msgs == ["older high", "older low"], str(msgs))

# --- candidates without a message_idx stay at the tail
r_unknown = _retriever([
    ("no idx", {"is_summary": False}, 0.9),
    ("indexed", {"message_idx": 3, "is_summary": True}, 0.4),
])
docs_u, metas_u, _ = r_unknown.query_messages("q", n_results=2)
chk("indexed candidates outrank unindexed ones", docs_u[0] == "indexed" and docs_u[1] == "no idx", str(docs_u))

# --- the pool grows until enough distinct out-of-window messages surface.
# Each message owns many chunk nodes, so the first pool is mostly in-window chunks.
class CountingChunker(FakeChunker):
    def __init__(self, rows):
        super().__init__(rows)
        self.ks = []

    def query_similar(self, query, n_results=5):
        self.ks.append(n_results)
        return super().query_similar(query, n_results)

window_rows = [(f"win-{i}-{j}", {"message_idx": 20 + i, "is_summary": j == 0}, 0.9 - 0.001 * i)
               for i in range(12) for j in range(4)]  # 48 in-window chunk nodes
old_rows = [(f"old-{i}", {"message_idx": i, "is_summary": True}, 0.5 - 0.01 * i) for i in range(5)]
r_grow = _retriever(window_rows + old_rows)
r_grow.chunker = CountingChunker(window_rows + old_rows)
# n_results=5 -> pool_k starts at 30 + 12 = 42 (all in-window), then doubles
m_idx = set(range(20, 32))
docs_g, metas_g, _ = r_grow.query_messages("q", n_results=5, exclude_idxs=m_idx)
chk("pool grows until enough out-of-window messages surface",
    len({m.get("message_idx") for m in metas_g}) == 5, str([m.get("message_idx") for m in metas_g]))
chk("growth doubles the pool at least once",
    len(r_grow.chunker.ks) >= 2 and r_grow.chunker.ks[1] == r_grow.chunker.ks[0] * 2,
    str(r_grow.chunker.ks))
chk("no in-window message is returned",
    not ({m.get("message_idx") for m in metas_g} & m_idx), str([m.get("message_idx") for m in metas_g]))

print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
sys.exit(1 if FAILS else 0)
