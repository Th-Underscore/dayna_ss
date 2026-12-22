"""strip_thinking: native think tags plus the hallucinated <details> wrapper.

The wrapper is a model artifact, not a prompt format: a reply that carries it teaches the
wrapper to later turns by appearing in context, so it is removed wherever it appears rather
than only at the head. The native-tag paths must behave exactly as before -- including the
trailing lstrip, which is load-bearing for every existing caller.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.text_parsing import strip_thinking, strip_response  # noqa: E402

OT, CT = "<" + "think>", "</" + "think>"
SEED_OT, SEED_CT = "<" + "seed:think>", "</" + "seed:think>"
ING_OT, ING_CT = "<" + "think" + "ing>", "</" + "think" + "ing>"
D_OT, D_CT = "<" + "details>", "</" + "details>"
TY = "<" + "type>thinking</" + "type>"
CN_O, CN_C = "<" + "content>", "</" + "content>"

# The real contaminated reply from a live run: the wrapper, then a full prose reply.
CONTAMINATED = (
    D_OT + "\n" + TY + "\n" + CN_O
    + 'Soren asked "We hold?" -- he wants confirmation we are locked in together. End on my own concrete action.'
    + CN_C + "\n" + D_CT + "\n\n"
    + '"We hold." My shoulder braces against his and I feel the basalt\'s cold bite through both our soles.'
)

checks = []


def check(name, ok, extra=""):
    checks.append((name, ok, extra))


check("the contaminated reply drops its wrapper entirely",
      strip_thinking(CONTAMINATED) == '\n\n"We hold." My shoulder braces against his and I feel the basalt\'s cold bite through both our soles.',
      repr(strip_thinking(CONTAMINATED)[:60]))

check("a clean reply is untouched, byte for byte",
      strip_thinking("We hold.") == "We hold.")

for label, block in [
    ("multi-line", D_OT + "\n" + TY + "\n" + CN_O + "plan a" + CN_C + "\n" + D_CT),
    ("one-line", D_OT + TY + CN_O + "plan a" + CN_C + D_CT),
    ("bare, no <type>", D_OT + "\n" + CN_O + "plan a" + CN_C + "\n" + D_CT),
    ("mid-reply", None),
]:
    if label == "mid-reply":
        raw = '"Start."\n\n' + D_OT + "\n" + TY + "\n" + CN_O + "plan a" + CN_C + "\n" + D_CT + '\n\n"End."'
        want = '"Start."\n\n\n\n"End."'
    else:
        raw = block + "\n\nWe hold."
        # no native tag -> the passthrough path returns as-is, newlines included
        want = "\n\nWe hold."
    check(f"{label} wrapper is removed", strip_thinking(raw) == want, repr(strip_thinking(raw)[:60]))

check("two wrappers are both removed",
      strip_thinking(D_OT + TY + CN_O + "a" + CN_C + D_CT + "\n" + D_OT + TY + CN_O + "b" + CN_C + D_CT + "\n\nprose").strip() == "prose")

# A <details> block that is NOT a thinking wrapper is content, not scaffolding.
CHECK_ONLY = D_OT + "\n" + "<type>citation</type>\n" + CN_O + "a real citation" + CN_C + "\n" + D_CT
check("a non-thinking <details> block survives",
      strip_thinking(CHECK_ONLY) == CHECK_ONLY, repr(strip_thinking(CHECK_ONLY)[:60]))

check("an unterminated native think tag still returns empty",
      strip_thinking(OT + "plan") == "")

check("native open+close returns what follows the close",
      strip_thinking(OT + "plan" + CT + "\n\nWe hold.") == "We hold.")

check("native close-only returns what follows the close",
      strip_thinking("stray" + CT + "\n\nWe hold.") == "We hold.")

check("the Seed-OSS tag form still strips",
      strip_thinking(SEED_OT + "plan" + SEED_CT + "\n\nWe hold.") == "We hold.")

# The `think`-with-`ing` tag name is what leaked into a live reply: it must strip by NAME, and an
# unterminated one must return empty (not the whole tagged text).
check("the -ing tag-name form strips",
      strip_thinking(ING_OT + "plan" + ING_CT + "\n\nWe hold.") == "We hold.")

check("an unterminated -ing tag returns empty",
      strip_thinking(ING_OT + "plan") == "")

check("close-only -ing form returns what follows the close",
      strip_thinking("stray" + ING_CT + "\n\nWe hold.") == "We hold.")

LEAKED_REPLY = (
    ING_OT + "\nLet me analyze the current situation. Key details:\n"
    "- my fingertips are on the basalt\n- his palm is in the groove\n"
    "I need to: react, add concrete action, ~100 words\n" + ING_CT
    + "\nGale's excuse lands flat because everyone can feel the stone under their hands."
)
check("a turn-011-shaped reply returns only the prose",
      strip_thinking(LEAKED_REPLY) == "Gale's excuse lands flat because everyone can feel the stone under their hands.",
      repr(strip_thinking(LEAKED_REPLY)[:60]))

check("the wrapper and a native tag in one reply both go",
      strip_thinking(D_OT + "\n" + TY + "\n" + CN_O + "a" + CN_C + "\n" + D_CT + "\n\n" + OT + "b" + CT + "\n\nWe hold.") == "We hold.")

check("empty input stays empty", strip_thinking("") == "")

check("strip_response drops the wrapper too (the DSS JSON path)",
      "<details" not in strip_response(CONTAMINATED))

check("strip_response preserves the prose tail of a contaminated reply",
      "We hold." in strip_response(CONTAMINATED))

print("\nstrip_thinking details-wrapper handling")
bad = [n for n, ok, _ in checks if not ok]
for n, ok, extra in checks:
    print(f"{'PASS ' if ok else 'FAIL '}  {n}" + (f"  [{extra}]" if extra else ""))
print(f"\n{len(checks)-len(bad)}/{len(checks)} checks passed")
if bad:
    print("FAILED: " + "; ".join(bad))
sys.exit(1 if bad else 0)