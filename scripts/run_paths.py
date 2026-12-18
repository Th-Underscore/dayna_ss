"""Run-directory resolution that survives the instruments' cwd.

These scripts lived in benchmarks/ and resolved `runs/<name>` against the process
cwd. Moved to scripts/, a bare name or a `benchmarks/runs/...` path would stop
resolving from the new location, so both invocation styles resolve against the
extension's own runs tree instead of the caller's directory.
"""
from __future__ import annotations

from pathlib import Path

RUNS_ROOT = Path(__file__).resolve().parent.parent / "benchmarks" / "runs"


def resolve_run(path) -> Path:
    """Return the run directory a caller meant, from any cwd.

    Accepts a full path, a path relative to the extension root
    (`benchmarks/runs/<name>`) or a bare run name, and always returns the given
    path unchanged when nothing better exists so error messages stay about the
    path the user actually typed.
    """
    given = Path(path)
    if given.is_absolute() or given.exists():
        return given
    for candidate in (RUNS_ROOT / given, RUNS_ROOT / given.name):
        if candidate.exists():
            return candidate
    return given