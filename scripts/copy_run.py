#!/usr/bin/env python3
"""Copy relevant run data and compress via ppmd.

Usage: python3 scripts/copy_run.py <soak_id> [seed] [--out DIR]
Example: python3 scripts/copy_run.py shounen_adventure__f4240a55
         python3 scripts/copy_run.py ./runs/shounen_adventure__f4240a55
         python3 scripts/copy_run.py /full/path/to/run --out /tmp/dss_soak

If seed is omitted, it's read from the run's manifest.json (args.seed).
If --out is omitted, defaults to /tmp/dss_soak."""

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from history_delta import DELTA_FILE, materialize  # noqa: E402


def find_runs_dir():
    """Locate the runs/ directory, trying cwd-relative then script-relative paths."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        Path("runs"),              # cwd is benchmarks/
        Path("."),                  # cwd is runs/ (verify via logs/ subdir)
        script_dir.parent / "benchmarks" / "runs",  # script-relative
    ]
    for c in candidates:
        if c == Path("."):
            # Only accept cwd as runs/ if it has a logs/ subdir
            if (c / "logs").is_dir():
                return c.resolve()
        elif c.is_dir():
            return c.resolve()
    print(f"Error: cannot find runs/ directory (tried: {[str(c) for c in candidates]})")
    sys.exit(1)


RUNS = find_runs_dir()
LOGS = RUNS / "logs"
DOCS = RUNS.parent / "docs"


def main():
    # Parse args: positional soak_id [seed], optional --out DIR
    args = sys.argv[1:]
    out_dir = None
    if "--out" in args:
        idx = args.index("--out")
        out_dir = args[idx + 1]
        del args[idx:idx + 2]

    soak_id = args[0]
    seed = args[1] if len(args) >= 2 else None

    # Resolve run path: absolute, relative, or bare name in RUNS
    src = Path(soak_id)
    if not src.is_absolute() and not src.exists():
        src = RUNS / soak_id
    if not src.exists() or not src.is_dir():
        print(f"Error: run directory not found: {src}")
        sys.exit(1)
    src = src.resolve()

    # Use the run's basename as the output folder name
    run_name = src.name

    # Read seed from manifest if not provided
    if seed is None:
        manifest = src / "manifest.json"
        if manifest.exists():
            import json
            with open(manifest) as f:
                seed = str(json.load(f)["args"]["seed"])
        else:
            print("Error: no seed provided and no manifest.json found")
            sys.exit(1)

    TMP = Path(out_dir) if out_dir else Path("/tmp/dss_soak")
    TMP.mkdir(parents=True, exist_ok=True)

    dest = TMP / run_name
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Copy root-level files + turn dirs (excluding sandbox)
    print(f"Copying {run_name} root (excluding sandbox) → {dest}/")
    for item in src.iterdir():
        if item.name in ("sandbox", "live"):
            continue
        dest_path = dest / item.name
        if item.is_dir():
            shutil.copytree(item, dest_path)
        else:
            shutil.copy2(item, dest_path)

    # 2. Copy last 2 sandbox turn dirs (by mtime)
    # Structure: sandbox/user_data/history/soak_<name>/soak_<seed>/<hash>/
    sandbox_src = src / "sandbox" / "user_data" / "history"
    if sandbox_src.exists():
        # Find the soak_<seed> dir (there may be a parent soak_<name> dir)
        seed_dir = None
        for d in sandbox_src.iterdir():
            if d.is_dir():
                candidate = d / f"soak_{seed}"
                if candidate.is_dir():
                    seed_dir = candidate
                    break
                # Also check if the dir itself is soak_<seed>
                if d.name == f"soak_{seed}":
                    seed_dir = d
                    break
        if seed_dir:
            turn_dirs = [d for d in seed_dir.iterdir() if d.is_dir()]
            turn_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            last_two = turn_dirs[:2]
            if last_two:
                print(f"Copying last 2 sandbox turns: {[d.name for d in last_two]}")
                for d in last_two:
                    # Preserve the full path structure
                    rel = d.relative_to(src)
                    dest_path = dest / rel
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    materialize(d)
                    shutil.copytree(d, dest_path)
                    # The copy has no ancestors to replay from.
                    (dest_path / DELTA_FILE).unlink(missing_ok=True)
            else:
                print("No turn dirs found in sandbox")
        else:
            print(f"No soak_{seed} dir found in sandbox/user_data/history/")
    else:
        print("No sandbox/user_data/history directory")

    # 3. Copy relevant logs (match by seed in filename)
    log_candidates = sorted(LOGS.glob(f"*s{seed}.log"))
    for log_file in log_candidates:
        shutil.copy2(log_file, TMP / log_file.name)
        print(f"Copied log: {log_file.name}")
    if not log_candidates:
        print(f"Warning: no log matching *s{seed}.log in {LOGS}")

    # 4. Copy analysis docs that reference this run's hash
    run_hash = run_name.split("__")[1] if "__" in run_name else run_name
    docs_dir = DOCS
    if docs_dir.exists():
        for f in docs_dir.iterdir():
            if f.is_file() and run_hash in f.name:
                shutil.copy2(f, TMP / f.name)
                print(f"Copied doc: {f.name}")

    # 5. Compress
    print(f"Compressing → {TMP / (run_name + '.7z')}")
    result = subprocess.run(
        ["ppmd", f"{run_name}.7z", "."],
        cwd=str(TMP),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"ppmd failed: {result.stderr}")
        sys.exit(1)
    print(f"Done: {TMP / (run_name + '.7z')}")


if __name__ == "__main__":
    main()