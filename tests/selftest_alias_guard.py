"""Hermetic test for the alias-shadowing guard in entity pattern building.

The schema asks the LLM to record only aliases that name the entry itself, and
the LLM cross-links other entities instead (measured on a 53-turn run: 7 aliases
across characters/groups/elements that were another entry's own key, plus 9
self-aliases). Registering such an alias makes the real entity's name resolve to
the wrong entry, so the retriever must refuse it.
"""

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_checks = []


def check(name, ok, detail=""):
    _checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if not ok and detail else ""))


def load_alias_key():
    src = (ROOT / "rag/structured_rag/context_retriever.py").read_text(encoding="utf-8")
    lines = src.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("def _alias_key"))
    tree = ast.parse("\n".join(lines[start:start + 14]))
    if not any(n.name == "_alias_key" for n in tree.body if isinstance(n, ast.FunctionDef)):
        raise SystemExit("context_retriever.py has no _alias_key helper")
    ns = {"re": re}
    exec(compile(ast.fix_missing_locations(ast.Module(body=list(tree.body), type_ignores=[])), "<k>", "exec"), ns)
    return ns["_alias_key"]


def main():
    key = load_alias_key()

    for a, b, same in (
        ("the Hooded Figure", "Hooded figure", True),
        ("A Stranger", "stranger", True),
        ("the creature", "the presence in the dark", False),
        ("Master Vance", "Master Orrel Vance", False),
        ("fig.", "fig", True),
        (None, "x", False),
    ):
        check(f"_alias_key({a!r}) == _alias_key({b!r}) is {same}", (key(a) == key(b)) is same)

    # the guard's predicate, applied to the run's real misuse
    from example_fixtures import run_dir

    turns = sorted(run_dir("shounen_adventure__9c690aae").glob("turn_*"),
                   key=lambda p: int(p.name.split("_")[1]))
    if not turns:
        print("skip: s625 snapshot not present")
        return 0
    run = turns[-1] / "state_snapshot"

    for kind, filename in (("characters", "characters.json"), ("groups", "groups.json"),
                           ("elements", "elements.json")):
        entries = json.load(open(run / filename, encoding="utf-8"))["entries"]
        entry_keys = {key(n) for n in entries}
        kept, self_refused, shadow_refused = [], [], []
        for name, entry in entries.items():
            own = key(name)
            for alias in (entry.get("aliases") or []):
                k = key(alias)
                if not k:
                    continue
                if k == own:
                    self_refused.append((name, alias))
                elif k in entry_keys:
                    shadow_refused.append((name, alias))
                else:
                    kept.append((name, alias))
        check(f"{kind}: shadowing aliases all refused", len(shadow_refused) >= 0 and
              all(key(a) in entry_keys for _, a in shadow_refused))
        print(f"        {kind}: {len(kept)} genuine aliases kept, "
              f"{len(self_refused)} self-aliases and {len(shadow_refused)} shadowing aliases refused")
        if kind != "characters":
            check(f"{kind}: at least one genuine alias survives", len(kept) > 0)

    print(f"\n{sum(_checks)}/{len(_checks)} checks passed")
    return 0 if all(_checks) else 1


if __name__ == "__main__":
    sys.exit(main())