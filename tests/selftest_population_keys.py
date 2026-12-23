"""Hermetic checks for canonical entry keys during first-scene population."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.agents.summarizer.population import _canonical_population_key  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


# An LLM re-spelling that only differs in underscores/case stores under the requested name.
check(_canonical_population_key({}, "Soren Hakari", "Soren_Hakari") == "Soren Hakari",
      "underscore variant stores under the requested key")
check(_canonical_population_key({}, "Soren Hakari", "SOREN-HAKARI") == "Soren Hakari",
      "hyphen/case variant stores under the requested key")
# An existing entry with the same normalized name is updated instead of duplicated.
check(_canonical_population_key({"Soren_Hakari": {}}, "Soren Hakari", "Soren Hakari") == "Soren_Hakari",
      "an existing normalized match is reused")
check(_canonical_population_key({"the Annex Caretaker": {}}, "annex caretaker") == "the Annex Caretaker",
      "article/case variant resolves to the stored key")
# A genuinely different spelling is preserved.
check(_canonical_population_key({}, "Kira", "Kira Hakari") == "Kira Hakari",
      "a different spelling keeps the LLM key")
# No candidate: store under the requested name.
check(_canonical_population_key({"Kira": {}}, "Soren Hakari") == "Soren Hakari",
      "no candidate stores under the requested key")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
