#!/usr/bin/env python3
"""Hermetic check: the replay scorer accepts needle term families.

Literal-span scoring is paraphrase-blind and has produced two wrong conclusions
(turn-058 and s618: replies wove the needle as "mother's unlit stone" and scored
planted=0). Term families fix that for explicitly declared gold sets.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from writer_replay import _needle_terms, score  # noqa: E402

failures = []

families = [{"terms": ["ember-stone", "mother's stone", "phantom frost", "cracked stone"]},
            {"terms": ["red-thread cuffs", "red thread", "crimson thread"]}]

hit = score("the phantom frost of our mother's unlit stone blooms in my chest", [], families)
if hit["n_planted"] != 1:
    failures.append(f"paraphrase family failed to match: {hit}")

hit2 = score("the ember-stone and her red-thread cuffs", [], families)
if hit2["n_planted"] != 2:
    failures.append(f"literal terms failed: {hit2}")

miss = score("nothing relevant is mentioned here at all", [], families)
if miss["n_planted"] != 0:
    failures.append(f"false positive: {miss}")

plain = score("the ember-stone", [], ["ember-stone", "ring-glass"])
if plain["n_planted"] != 1:
    failures.append(f"plain-string needles broken: {plain}")

named = score("Kira and Soren stand together", ["Kira", "Soren", "Hesper"], [])
if named["n_named"] != 2:
    failures.append(f"named roster broken: {named}")

if not _needle_terms({"terms": ["a", "b"]}) or _needle_terms("x") != ["x"]:
    failures.append("_needle_terms shape handling broken")

if failures:
    print("FAILED:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("ALL PASSED: needle term families + plain strings + roster matching")
