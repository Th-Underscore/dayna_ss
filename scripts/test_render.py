#!/usr/bin/env python3
"""Render all format templates against example data to inspect output."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.formatting import _get_jinja_env

EXAMPLE = os.path.join(os.path.dirname(__file__), "../user_data/example")

def load(name):
    path = os.path.join(EXAMPLE, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def main():
    templates = load("format_templates")
    if not templates:
        print("ERROR: no format_templates.json")
        return

    env = _get_jinja_env()

    # Load all data
    data = {
        "general_info": load("general_info") or {},
        "current_scene": load("current_scene") or {},
        "characters": load("characters") or {"entries": {}},
        "groups": load("groups") or {"entries": {}},
        "elements": load("elements") or {"entries": {}},
        "events": load("events") or {},
        "arcs": load("arcs") or {},
        "knowledge": load("knowledge") or {"entries": {}},
    }

    # Build context for each template type
    # The events data has offscreen/scenes/chapters/beats
    events_data = data["events"]

    # Context order from templates
    context_order = templates.get("_context_order", [])
    print(f"Context order: {[i.get('type') for i in context_order]}\n")

    for item in context_order:
        ttype = item.get("type")
        if ttype not in templates or ttype == "_context_order":
            print(f"=== {ttype}: no template ===\n")
            continue

        template_str = templates[ttype]

        # Determine which data to pass
        attr = item.get("attr", ttype)
        if ttype == "lines":
            d = {"messages": [], "metadata": []}
        elif ttype in ("character_list", "group_list", "element_list"):
            d = data.get(attr, {"entries": {}})
        elif ttype == "current_scene_now":
            d = data.get("current_scene", {})
        else:
            d = data.get(attr, {})

        if not d:
            print(f"=== {ttype}: no data ===\n")
            continue

        # Build context
        ctx = {
            "data": d,
            "path": attr,
            "subjects": data,
            "metadata": [],
            "_stale_entities": [],
            "scene_names": {},
        }

        try:
            tmpl = env.from_string(template_str)
            rendered = tmpl.render(**ctx).strip()
        except Exception as e:
            rendered = f"ERROR: {e}"

        print(f"{'='*60}")
        print(f"=== {ttype} ===")
        print(f"{'='*60}")
        print(rendered if rendered else "(empty)")
        print()

if __name__ == "__main__":
    main()