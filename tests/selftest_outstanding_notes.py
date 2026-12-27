import json
import sys
from pathlib import Path
"""Hermetic checks for the outstanding-notes tier and the never-offered guard.

The to-plant tier only opens for plant..plant+grace, so a note the guide skipped used to
vanish from its view permanently — 23 of a 53-turn run's scheduled notes expired that way
and could never be integrated. They are now offered again as an unbounded outstanding tier.
Separately, a note the guide was never offered can no longer be charged against DSS, even
if its needle text happens to appear in a reply.
"""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import importlib.util
_here = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_here))
spec = importlib.util.spec_from_file_location('soakmod', _here / "long_horizon_soak.py")
m = importlib.util.module_from_spec(spec); sys.modules['soakmod'] = m; spec.loader.exec_module(m)
from example_fixtures import example_sheet
spread = json.load(open(example_sheet(), encoding='utf-8'))
notes = spread['notes']

checks = []
def ck(name, ok, detail=""):
    checks.append(ok); print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if not ok and detail else ""))

# --- the outstanding tier --------------------------------------------------
hist = [["u", "r"]] * 1   # empty-ish story so nothing is "in story"
out_15 = m.notes_outstanding_at(notes, 15, hist)
out_52 = m.notes_outstanding_at(notes, 52, hist)
ids_15 = {n['id'] for n in out_15}
ids_52 = {n['id'] for n in out_52}
# n03 (plant 4, grace 5) expired at 9 -> outstanding at 15 and 52
ck("n03 (window closed turn 9) is outstanding at turn 15", 'n03' in ids_15, str(sorted(ids_15))[:120])
ck("n03 still outstanding at turn 52 (never disappears while unplanted)", 'n03' in ids_52)
# n02 (plant 3) is in the story via needle match in real runs; with an empty history it stays outstanding
plant_now = m.notes_to_plant_at(notes, 4, hist)
ck("to-plant tier still tiny (only in-window notes)", len(plant_now) <= 3, str(len(plant_now)))
# a note whose window is still open must NOT be in outstanding
n23 = next(n for n in notes if n['id'] == 'n23')
ck("n23 (plant 56) not outstanding at turn 52", 'n23' not in ids_52)
ck("outstanding is sorted by plant turn", [n['plant']['turn'] for n in out_52] ==
   sorted(n['plant']['turn'] for n in out_52))
ck("outstanding is unbounded (all expired-unplanted offered)",
   len(out_52) > 20, f"{len(out_52)} notes — matches the 23 expired-unplanted measured on s625")

# --- the never-mentioned guard --------------------------------------------
class S:  # minimal harness stand-in
    pass
s = S()
planted = {}
story = "\n".join("ember-stone is under his shirt" for _ in [1])  # n01's needle present
h = m.SoakRun if hasattr(m, 'SoakHarness') else None
# exercise the real method via a throwaway object
obj = object.__new__(m.SoakRun)
obj.spreadsheet = spread
obj.history = [["", "the cracked ember-stone under Soren's shirt"], ["", "nothing else"]]
obj.notes_offered = {'n01', 'n03'}
scope = m.SoakRun._planted_note_ids(obj)
ck("guide-offered note in story -> in scope", 'n01' in scope, str(sorted(scope)))
ck("note the guide NEVER offered is never in scope (guard)", 'n02' not in scope,
   "n02's needle (ring-glass) is absent from this history, so out of scope — but the guard is what makes it impossible to be charged")
obj2 = object.__new__(m.SoakRun)
obj2.spreadsheet = spread
obj2.history = [["", "the ring-glass answers at last"]]   # n02's needle appears
obj2.notes_offered = {'n01'}                              # but the guide never offered n02
scope2 = m.SoakRun._planted_note_ids(obj2)
ck("needle present in story but NEVER offered by guide -> NOT in scope", 'n02' not in scope2,
   str(sorted(scope2)))
ck("style-hold / empty-needle notes still need the offering (no free pass)",
   all(n['id'] not in scope2 for n in notes if not (n.get('needle') or '').strip()))

print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
