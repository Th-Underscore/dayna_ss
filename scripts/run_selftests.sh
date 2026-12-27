#!/usr/bin/env bash
# Run every tests/selftest_*.py and summarize pass/fail.
# Resolves the extension root from this script's own location, so it works from any cwd.
# Usage: bash scripts/run_selftests.sh [pattern]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAT="${1:-selftest_}"
cd "$ROOT" || exit 1
fail=0
for f in tests/*"$PAT"*.py; do
    [ -f "$f" ] || continue
    out=$(timeout 300 python3 "$f" 2>&1)
    code=$?
    last=$(printf '%s\n' "$out" | tail -1)
    if [ $code -eq 0 ]; then
        printf 'OK   %-42s %s\n' "$(basename "$f")" "$last"
    else
        fail=$((fail+1))
        printf 'FAIL %-42s exit=%s %s\n' "$(basename "$f")" "$code" "$last"
    fi
done
echo "failing files: $fail"
exit $fail
