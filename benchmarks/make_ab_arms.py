"""Build the Wave 2 Stage 1 A/B arms from tmp.sh, verbatim plus one flag.

Both arms must be identical except for `--freeze-scene-prefix`, and must keep whatever
launch shape tmp.sh currently has (no model boot, poll_http only). Written as a file
rather than an inline pipeline so nothing is re-interpreted by the shell.

The flag is inserted only on the ACTIVE soak line: the same argument text also appears
on the commented-out `#python3` alternative, and a whole-file replace flags both, which
is how an earlier version of this script silently produced a duplicated flag.
"""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAG = "--freeze-scene-prefix"
ARM_CONTROL = HERE / "tmp_ab_control.sh"
ARM_FREEZE = HERE / "tmp_ab_freeze.sh"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default=None,
                    help="seed for both arms (default: keep tmp.sh's seed)")
    args = ap.parse_args()

    raw = (HERE / "tmp.sh").read_text(encoding="utf-8")
    base = re.sub(r"^SEED=\d+$", f"SEED={args.seed}", raw, count=1,
                  flags=re.M) if args.seed else raw

    freeze_lines = []
    for line in base.split("\n"):
        if ("long_horizon_soak.py" in line
                and not line.lstrip().startswith("#")
                and FLAG not in line):
            line = line.replace("--director off", "--director off " + FLAG)
        freeze_lines.append(line)
    freeze = "\n".join(freeze_lines)

    live = [l for l in freeze.split("\n")
            if "long_horizon_soak.py" in l and not l.lstrip().startswith("#")]
    live_c = [l for l in base.split("\n")
              if "long_horizon_soak.py" in l and not l.lstrip().startswith("#")]
    checks = [
        ("freeze arm carries the flag exactly once", freeze.count(FLAG) == 1),
        ("control carries no flag", base.count(FLAG) == 0),
        ("exactly one active soak line", len(live) == 1),
        ("that line carries the flag", FLAG in live[0]),
        ("no active parrun line", sum(
            1 for l in freeze.split("\n")
            if "parrun" in l and not l.lstrip().startswith("#")) == 0),
        # the decisive property: strip the flag out of both and they are identical
        ("arms differ only by the flag",
         live[0].replace(FLAG, "").split() == live_c[0].replace(FLAG, "").split()),
    ]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in checks):
        return 1

    ARM_CONTROL.write_text(base, encoding="utf-8")
    ARM_FREEZE.write_text(freeze, encoding="utf-8")
    print(f"\nwrote {ARM_CONTROL.name} and {ARM_FREEZE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())