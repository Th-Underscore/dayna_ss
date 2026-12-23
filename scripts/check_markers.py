#!/usr/bin/env python3
"""Check that path markers in format_templates.json match the stripping regex."""
import json, re, os

FT = os.path.join(os.path.dirname(__file__), "../user_data/example/format_templates.json")
with open(FT) as f:
    d = json.load(f)

# The stripping regex from formatted_data.py strip_markers
STRIP_RE = re.compile(r"[ \t]*<{12} [^\n]*")
# Count < in the regex
regex_lt = 12
print(f"Stripping regex expects {regex_lt} < chars")

# Check each template for the actual marker count
for key, val in d.items():
    if not isinstance(val, str) or "<" not in val:
        continue
    # Find all marker sequences
    markers = re.findall(r"(<+)", val)
    if markers:
        counts = set(len(m) for m in markers)
        status = "OK" if counts == {regex_lt} else "MISMATCH"
        print(f"  {key}: marker counts = {sorted(counts)} [{status}]")

# Simulate stripping on a rendered line
test = f"text {('<' * regex_lt)} some.path"
cleaned = STRIP_RE.sub("", test)
print(f"\nStrip test:")
print(f"  Before: {test}")
print(f"  After:  {cleaned!r}")
print(f"  Stripped: {test != cleaned}")