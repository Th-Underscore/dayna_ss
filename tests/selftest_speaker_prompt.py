"""The speaker-ID prompt must carry the latest exchange, marked with speaker names.

Attribution is a question about the exchange: who "I"/"he"/"she" is can only be resolved from
the partner message. The exchange reaches the prompt as a string the engine already rendered,
so the prompt asserts nothing about person, slot, or which message is being analysed -- the
markers carry it, in the same §-indexed form the engine renders them everywhere else.

The regression this locks: chunk_message -- the path that stores the reply, i.e. the one every
turn actually exercises -- used to call _determine_speakers(paragraph) with no exchange at
all, so the block was never built and the speaker-ID call analysed a paragraph in isolation.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "agents", REPO.parent):
    sys.path.insert(0, str(p))

from dayna_ss.agents.summarizer.core import Summarizer  # noqa: E402
from dayna_ss.rag.structured_rag.message_chunker import MessageChunker  # noqa: E402

USER = ("We hold? I am watching from the gate. The queue breathes around me and I have not moved "
        "since the first pair stepped through. Vance's covered arm hangs at his side.")
ASST = ("I keep my palm flat on the basalt and let the cold of it reach me before I answer. The "
        "burning in my veins has a cadence now, a slow half-beat that is not mine. Vance's "
        "covered arm swings once, dismissive. I answer him without looking away.")

STATE = {"name1": "Kira Hakari", "name2": "Soren Hakari"}


def capture(exchange, paragraph):
    """Drive the real _determine_speakers and return the prompt it built."""
    c = MessageChunker.__new__(MessageChunker)
    c.summarizer = SimpleNamespace(last=SimpleNamespace(custom_state=dict(STATE)))
    c.use_llm_for_speakers = True

    seen = {}
    c.summarizer.generate_with_sse = (
        lambda prompt, state=None, *a, **kw: (seen.__setitem__("p", prompt), ("[]", ""))[1]
    )
    c.nlp = lambda text: SimpleNamespace(sents=[])
    c.speakers_key = "characters"
    c.character_name_patterns = {}
    c._determine_speakers(paragraph, exchange)
    return seen.get("p", "")


def forwarded(exchange):
    """Run the real chunk_message/process_message and return the exchange it forwarded."""
    got = {}

    def record(paragraph, exchange_):
        got["exchange"] = exchange_
        got["paragraph"] = paragraph
        raise _Sentinel

    import dayna_ss.rag.structured_rag.message_chunker as mc

    c = MessageChunker.__new__(MessageChunker)
    c.current_scene_data = {}
    c.speakers_key = "characters"
    c.name_patterns = {}
    c._determine_speakers = record
    c.storage_dir = Path("/tmp/selftest_speaker_prompt_docstore")
    c.index = SimpleNamespace(
        docstore=SimpleNamespace(docs={}),
        storage_context=SimpleNamespace(persist=lambda **_kw: None),
    )
    # nltk is a module global the background importer fills; an isolated test process may run
    # before it resolves, so the stub stands in for the resolved module.
    real_nltk = mc.nltk
    mc.nltk = SimpleNamespace(sent_tokenize=lambda s: [s])
    try:
        try:
            c.chunk_message(ASST, 15, "2026-12-15T00:00:00", exchange=exchange)
        except _Sentinel:
            pass
        try:
            c.process_message(ASST, 15, "2026-12-15T00:00:00", exchange=exchange)
        except _Sentinel:
            pass
        try:
            c.update_message_speakers(15, exchange)
        except _Sentinel:
            pass
    finally:
        mc.nltk = real_nltk
    return got


class _Sentinel(Exception):
    pass


checks = []


def check(name, ok, extra=""):
    checks.append((name, ok, extra))


rendered = Summarizer.format_dialogue(
    SimpleNamespace(), STATE, [[USER, ASST]], offset=7
)
odd = capture(rendered, ASST)
check("both halves of the exchange reach the prompt", USER in odd and ASST in odd)
check("§-indexed speaker markers, engine-identical form", "§14§ Kira Hakari:" in odd and "§15§ Soren Hakari:" in odd)
check("the exchange is fenced from the analysed paragraph", "---\n\nText to analyze:" in odd)
check("no assert about person, slot, or which message", "first person" not in odd and "message being analyzed" not in odd)
check("no role-slot labels remain", "user turn:" not in odd and "assistant reply:" not in odd)
check("the analysed paragraph is still the Text to analyze block", ASST in odd.split("Text to analyze:")[-1])
check("the closed instruction survives", "Return an empty array" in odd)

even = capture(rendered, USER)
check("even parity renders the same exchange", "§14§ Kira Hakari:" in even and "§15§ Soren Hakari:" in even)
check("even parity: the analysed paragraph is the Text: block", USER in even.split("Text to analyze:")[-1])

check("no exchange degrades to no block, prompt intact",
      "### Latest exchange" not in capture(None, ASST) and "Return an empty array" in capture(None, ASST))
check("an empty-string exchange degrades the same way", "### Latest exchange" not in capture("", ASST))

fwd = forwarded(rendered)
check("chunk_message forwards the exchange (the reported defect)",
      fwd.get("exchange") == rendered and fwd.get("paragraph") == ASST)

# The offset the engine hands the renderer decides the absolute indices, and they must match the
# message indices the chunker stamps: len(history) counts the current exchange itself, so using it
# as the offset stamps every index in the scaffold two too high.
history = [["<|BEGIN-VISIBLE-CHAT|>", "greeting"], [USER, ASST]]
true_user, true_reply = (len(history) - 1) * 2, (len(history) - 1) * 2 + 1
scaffold = Summarizer.format_dialogue(SimpleNamespace(), STATE, [[USER, ASST]], offset=len(history) - 1)
check(f"scaffold offset stamps the true indices ({true_user}/{true_reply})",
      f"§{true_user}§ Kira Hakari:" in scaffold and f"§{true_reply}§ Soren Hakari:" in scaffold)
check("the two-high offset is what the old expression produced",
      f"§{len(history) * 2}§ Kira Hakari:"
      in Summarizer.format_dialogue(SimpleNamespace(), STATE, [[USER, ASST]], offset=len(history)))

print("\nspeaker-ID prompt carries the marker-annotated latest exchange")
bad_names = [n for n, ok, _ in checks if not ok]
for n, ok, extra in checks:
    print(f"{'PASS ' if ok else 'FAIL '}  {n}" + (f"  [{extra}]" if extra else ""))
print(f"\n{len(checks)-len(bad_names)}/{len(checks)} checks passed")
if bad_names:
    print("FAILED: " + "; ".join(bad_names))
sys.exit(1 if bad_names else 0)