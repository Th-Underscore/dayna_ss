"""Committed example fixtures, so the selftests run on a clean checkout.

`benchmarks/examples/` holds trimmed copies of real run artifacts (the long-horizon
spreadsheet, a handful of turn snapshots). `benchmarks/runs/` and
`benchmarks/spreadsheets/` are untracked and hold the full multi-hundred-megabyte runs,
so a test that needs one of those still skips when it is absent.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "benchmarks" / "examples"
RUNS = REPO / "benchmarks" / "runs"


def example_sheet() -> Path:
    """The committed copy of the long-horizon spreadsheet."""
    return EXAMPLES / "shounen_twins.json"


def run_dir(name: str) -> Path:
    """The full local run if it is present, else the committed trimmed example."""
    full = RUNS / name
    return full if full.is_dir() else EXAMPLES / "runs" / name
