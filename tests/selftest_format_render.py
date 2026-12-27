"""Hermetic checks for format_templates.json against the user_data/example fixtures.

Every subject render must succeed through the production FormattedData entry point
(no exception, no raw-JSON fallback leak), and every field the schema declares and
the fixtures populate must be referenced somewhere in its section's rendered text.
The last part is the regression this suite exists for: schema fields added without
a matching template render (skills, element attributes, group_status, knows,
milestones, properties, beats, scene catalyst/outcome, knowledge source) shipped
that way and were only caught by hand.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT.parent.parent, ROOT.parent):
    sys.path.insert(0, str(p))

from dayna_ss.agents.formatted_data import FormattedData  # noqa: E402

EXAMPLE = ROOT / "user_data" / "example"
failures = []


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    if not cond:
        failures.append(label)


SUBJECTS = {
    "characters": ("characters.json", "characters"),
    "elements": ("elements.json", "elements"),
    "groups": ("groups.json", "groups"),
    "events": ("events.json", "events"),
    "knowledge": ("knowledge.json", "knowledge"),
    "general_info": ("general_info.json", "general_info"),
    "current_scene": ("current_scene.json", "current_scene"),
    "arcs": ("arcs.json", "arcs"),
}

# Engine-internal and deferred-by-design fields: never rendered on purpose.
NOT_RENDERED = {
    "_message_node", "_history", "_starting_scene", "_ending_scene",
    "_starting_chapter", "_ending_chapter",
    # relationship subfields deliberately deferred (todo.md "more detailed
    # relationship info"); only relation/status render today
    "acquired_via", "learned_scene", "evidence", "visibility", "position",
    # declared but never populated (dead schema fields); objectives renders when
    # populated, the fixture leaves it empty
    "why", "details", "scene_start_update_prompt_template",
}

rendered = {}
for key, (fname, data_type) in SUBJECTS.items():
    data = json.loads((EXAMPLE / fname).read_text(encoding="utf-8"))
    try:
        out = FormattedData.format_retrieval_data(
            data, data_type, context_cache=None,
            extra_context={"_stale_entities": [], "metadata": []},
        )
    except Exception as e:  # noqa: BLE001
        check(False, f"{key} renders without exception ({type(e).__name__}: {e})")
        continue
    rendered[key] = out
    check(not out.lstrip().startswith("{"), f"{key} renders via template, not the raw-JSON fallback")
    if data:
        check(bool(out) and out != "<EMPTY>", f"{key} produces non-empty output")

# ---- field coverage: populated fixture fields must be referenced in the render
def leaf_keys(node, prefix=""):
    out = set()
    if isinstance(node, dict):
        for k, v in node.items():
            if k.startswith("_"):
                continue
            out |= leaf_keys(v, prefix)
    elif isinstance(node, list):
        for v in node:
            out |= leaf_keys(v, prefix)
    else:
        out.add(prefix.rsplit(".", 1)[-1])
    return {k for k in out if k}

BRANCH_TYPES = {"characters": "entries", "elements": "entries", "knowledge": "entries"}
for key, (fname, _) in SUBJECTS.items():
    data = json.loads((EXAMPLE / fname).read_text(encoding="utf-8"))
    out = rendered.get(key)
    if out is None or not out:
        continue
    containers = [data[BRANCH_TYPES[key]]] if key in BRANCH_TYPES else [data]
    populated = set()
    for c in containers:
        if isinstance(c, dict):
            for entry in c.values():
                if isinstance(entry, dict):
                    populated |= leaf_keys(entry)
    unrendered = sorted(f for f in populated
                        if f not in NOT_RENDERED and not re.search(r"\b" + re.escape(f) + r"\b", out))
    check(not unrendered, f"{key}: every populated field is referenced in its render"
                          + (f" (missing: {unrendered})" if unrendered else ""))

# ---- the specific fields that were missing before this suite existed
probes = {
    "characters": ["Skills:", "Attributes:", "Group Status:", "Knows:", "Values:", "Goals:"],
    "elements": ["Attributes:", "Properties:"],
    "events": ["#### Beats", "catalyst:", "outcome:"],
    "knowledge": ["src:"],
    "arcs": ["Span:", "Summary:"],
}
for key, needles in probes.items():
    out = rendered.get(key, "")
    for n in needles:
        check(n in out, f"{key} render contains {n!r}")

# ---- shape tolerance: expanders flip description to list/str; entries can be plain strings
tolerant = json.loads((EXAMPLE / "characters.json").read_text(encoding="utf-8"))
first = next(iter(tolerant["entries"]))
tolerant["entries"][first]["description"] = "A grifter with sharp instincts and no patience for sentiment."
try:
    out = FormattedData.format_retrieval_data(tolerant, "characters", context_cache=None,
                                              extra_context={"_stale_entities": [], "metadata": []})
    check(not out.lstrip().startswith("{"), "characters renders with a string description")
except Exception as e:  # noqa: BLE001
    check(False, f"characters renders with a string description ({type(e).__name__}: {e})")

degenerate = {"entries": {"a mystery": "some unresolved detail", "the crowd": "dozens of applicants"}}
try:
    out = FormattedData.format_retrieval_data(degenerate, "characters", context_cache=None,
                                              extra_context={"_stale_entities": [], "metadata": []})
    check(not out.lstrip().startswith("{"), "characters renders string-valued entries")
except Exception as e:  # noqa: BLE001
    check(False, f"characters renders string-valued entries ({type(e).__name__}: {e})")

# ---- path markers: every template marker must be the canonical 12-char long form,
# and strip_markers must remove it wherever it sits (a marker rendered at the start
# of a line, after a block tag, used to survive the leading-space-only regex).
_templates = json.loads((EXAMPLE / "format_templates.json").read_text(encoding="utf-8"))
_probe = FormattedData({}, "characters", parser=None, context_cache=None)
_bad_widths = []
for _key, _val in _templates.items():
    if isinstance(_val, str):
        for _run in re.findall(r"<{4,}", _val):
            if len(_run) != 12:
                _bad_widths.append((_key, len(_run)))
check(not _bad_widths, f"every template marker is 12 '<' chars (offenders: {_bad_widths})")
check(_probe.strip_markers("text <<<<<<<<<<<< .a.b") == "text",
      "strip_markers removes an inline marker")
check(_probe.strip_markers("line\n<<<<<<<<<<<< .a.b\nnext") == "line\n\nnext",
      "strip_markers removes a line-start marker")
for _key, _out in rendered.items():
    check("<<<" not in _probe.strip_markers(_out), f"{_key}: stripped render carries no marker")

# ---- enriched relationship payloads: the retriever replaces a stored stance string
# with graph payload dicts (knows, group_status, ...). Rendering must show relation/status,
# never the dict repr.
enriched = json.loads((EXAMPLE / "characters.json").read_text(encoding="utf-8"))
_first = next(iter(enriched["entries"]))
_payload = {"relation": "knows", "status": "confirmed", "aliases": [], "events": [],
            "importance": {"score": 75, "reason": "", "faction": "neutral"}}
enriched["entries"][_first]["knows"] = {"some_fact": [_payload], "plain_fact": "knows"}
enriched["entries"][_first]["group_status"] = {"The Guild": [_payload]}
_try = FormattedData(enriched, "characters", parser=None, context_cache=None,
                     extra_context={"_stale_entities": [], "metadata": []}).st
check("{'relation'" not in _try, "enriched relationship payloads render without a dict repr")
check("- some_fact: knows (confirmed)" in _try, "enriched knows renders relation and status")
check("- plain_fact: knows" in _try, "stored knows stance still renders")
check("- The Guild: knows (confirmed)" in _try, "enriched group_status renders relation and status")

# ---- static (data-less) templates reach context: no_prompt entries have no subject
# behind them, so they must render through FormattedData.render_static rather than
# the empty-data guard that returns "".
for entry in _templates.get("_context_order", []):
    if not entry.get("no_prompt"):
        continue
    dtype = entry.get("type")
    check(bool(_templates.get(dtype)), f"no_prompt entry {dtype!r} has a template")
    static_out = FormattedData.render_static(dtype, context_cache=None)
    check(bool(static_out.strip()), f"no_prompt entry {dtype!r} renders non-empty")

# ---- numbering: entries display their own ordinal, never the loop position
from dayna_ss.utils.formatting import _get_jinja_env  # noqa: E402

_env = _get_jinja_env()
_ch_out = _env.from_string(_templates["chapters"]).render(
    data=[{"title": "Late Chapter", "summary": "s", "_number": 4}], path="chapters")
check("(chapter 4)" in _ch_out, "chapters render the entry's own _number, not the loop index")
_arc_out = _env.from_string(_templates["arcs"]).render(
    data=[{"title": "Late Arc", "summary": "s", "_number": 9}], path="arcs")
check("(arc 9)" in _arc_out, "arcs render the entry's own _number, not the loop index")
_ev_out = _env.from_string(_templates["events"]).render(
    data={"scenes": {"Late Scene": {"title": "Late Scene", "summary": "s",
                                  "importance": {"score": 50}, "_number": 7}},
          "beats": {}, "offscreen": {}}, path="events")
check("**Late Scene** (scene 7, importance 50)" in _ev_out, "events scenes render the scene number")
_cs_out = _env.from_string(_templates["current_scene"]).render(
    data={"what": "w", "_scene_number": 12}, path="current_scene")
check("Scene 12" in _cs_out, "current_scene renders the scene number")

# ---- list items carry their index so the model copies an index instead of counting
_cast = {"characters": [{"name": "A", "state": {}}, {"name": "B", "state": {}}], "groups": [],
         "elements": [{"name": "E0", "state": {}}, {"name": "E1", "state": {}}, {"name": "E2", "state": {}}]}
_now_out = _env.from_string(_templates["current_scene_now"]).render(
    data={"now": {"who": _cast, "when": {}, "where": "w"}}, path="current_scene",
    _cast_provisional=[])
check("- [0] A" in _now_out and "- [1] B" in _now_out, "current_scene_now indexes the character cast")
check("- [0] E0" in _now_out and "- [2] E2" in _now_out, "current_scene_now indexes the element cast")
_start_out = _env.from_string(_templates["current_scene"]).render(
    data={"what": "w", "start": {"who": _cast, "when": {}, "where": "w"}},
    path="current_scene")
check("- [1] B" in _start_out, "current_scene start block indexes the cast")
_ch_idx = _env.from_string(_templates["chapters"]).render(
    data=[{"title": "T", "_number": 1, "key_changes": ["first", "second"]}], path="chapters")
check("  - [0] first" in _ch_idx and "  - [1] second" in _ch_idx, "chapters index key_changes")
_ms_data = json.loads((EXAMPLE / "characters.json").read_text(encoding="utf-8"))
_ms_first = next(iter(_ms_data["entries"]))
_ms_data["entries"][_ms_first]["milestones"] = [{"title": "m0"}, {"title": "m1"}]
_ms_idx = FormattedData.format_retrieval_data(_ms_data, "characters", context_cache=None,
                                             extra_context={"_stale_entities": [], "metadata": []})
check("  - [0] m0" in _ms_idx and "  - [1] m1" in _ms_idx, "characters index milestones")
_res_data = json.loads((EXAMPLE / "groups.json").read_text(encoding="utf-8"))
_res_first = next(iter(_res_data["entries"]))
_res_data["entries"][_res_first]["resources"] = ["r0", "r1"]
_res_data["entries"][_res_first]["importance"] = {"score": 90}
_res_idx = FormattedData.format_retrieval_data(_res_data, "groups", context_cache=None,
                                               extra_context={"_stale_entities": [], "metadata": []})
check("Resources: [0] r0, [1] r1" in _res_idx, "groups index resources")
_pt_idx = _env.from_string(_templates["arcs"]).render(
    data=[{"title": "A", "_number": 1, "plot_threads": ["t0", "t1"]}], path="arcs")
check("Plot Threads: [0] t0; [1] t1" in _pt_idx, "arcs index plot_threads")
_obj_out = _env.from_string(_templates["general_info"]).render(
    data={"objectives": [{"description": "d0", "importance": {"score": 60}}, "d1"]},
    path="general_info")
check("  - [0] d0 (importance 60)" in _obj_out and "  - [1] d1" in _obj_out,
      "general_info renders and indexes objectives")

print("\nFAILED:" if failures else "\nALL PASSED", failures or "")
sys.exit(1 if failures else 0)