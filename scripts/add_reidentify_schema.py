"""Add the reidentify feature's schema declarations (sceneagg; regenerate noschema after).

Three declarations, each a schema-level statement of something the engine already
knows but had nowhere to read from:
  - `alias_field` per entry map: which field carries the entity's other names, so
    the merge can retire a losing key as an alias instead of orphaning it.
  - `reidentify_query_prompt_template` per entry map: the identity-arbitration
    gate's wording, owned by the schema like every other prompt.
  - `aliases` on Character and Element, which the retriever already reads
    generically but those two dataclasses never declared.
"""

import json
import sys

SCENEAGG = "user_data/example/schemas/subjects_schema_sceneagg.json"

GATE_TEMPLATE = (
    "A proposed new entry in this section may be the same entity as an existing one.\n\n"
    "PROPOSED NEW ENTRY NAME: {{ entry_name }}\n"
    "EXISTING ENTRY: {{ candidate }}\n"
    "EXISTING ENTRY STATE: {{ candidate_data }}\n\n"
    "Decide whether these two describe the SAME entity under different names, or two DIFFERENT entities.\n\n"
    "If they are the same entity, respond with ONLY the single name that should be the entry key — "
    "the clearest and most complete form of the name (a title, honorific or epithet only when it is "
    "actually part of the entity's identity). If they are different entities, respond with only 'NO'. "
    "Never explain, and never invent a name that appears in neither."
)

ALIAS_PLACEHOLDER_CHARACTER = (
    "Alternative names or titles for this character. A genuine alias names THIS entry only (a nickname, "
    "title, or handle referring to this same entity). It is NOT the name of a different, separately-tracked "
    "entity. If a term names another entry in the roster, do not list it here — it belongs on that entity's "
    "own entry (record shared/undercover/impersonation identities as a relationship or milestone, not as "
    "an alias)."
)

ALIAS_PLACEHOLDER_ELEMENT = (
    "Alternative names or titles for this element (a nickname, designation, or handle referring to this "
    "same entity). A genuine alias names THIS entry only. It is NOT the name of a different, "
    "separately-tracked entity; if a term names another entry in the roster, do not list it here — it "
    "belongs on that entity's own entry."
)

MAPS = ("CharacterMap", "GroupMap", "ElementMap")


def main() -> int:
    with open(SCENEAGG, encoding="utf-8") as f:
        raw = f.read()
    data = json.loads(raw)
    defs = data["definitions"]

    # alias field on the two entry types that lack it (Group already has one)
    for class_name, placeholder in (
        ("Character", ALIAS_PLACEHOLDER_CHARACTER),
        ("Element", ALIAS_PLACEHOLDER_ELEMENT),
    ):
        fields = defs[class_name].get("fields")
        if "aliases" in fields:
            print(f"{class_name}.aliases already declared", file=sys.stderr)
            continue
        items = list(fields.items())
        out = {}
        for key, value in items:
            out[key] = value
            if key == "kind" or (class_name == "Character" and key == "description"):
                out["aliases"] = "list[str]"
        if "aliases" not in out:
            out["aliases"] = "list[str]"
        defs[class_name]["fields"] = out
        defs[class_name].setdefault("defaults", {})["aliases_placeholder"] = placeholder

    # per-map declarations
    for map_name in MAPS:
        defaults = defs[map_name].setdefault("defaults", {})
        if "alias_field" in defaults:
            continue
        rebuilt = {}
        for key, value in defaults.items():
            rebuilt[key] = value
            if key == "gate_check_prompt_template":
                rebuilt["alias_field"] = "aliases"
                rebuilt["reidentify_query_prompt_template"] = GATE_TEMPLATE
        if "alias_field" not in rebuilt:
            rebuilt["alias_field"] = "aliases"
            rebuilt["reidentify_query_prompt_template"] = GATE_TEMPLATE
        defs[map_name]["defaults"] = rebuilt

    out = json.dumps(data, indent=4, ensure_ascii=False)
    with open(SCENEAGG, "w", encoding="utf-8") as f:
        f.write(out)
    print("sceneagg updated: alias_field + reidentify_query_prompt_template on", ", ".join(MAPS),
          "+ aliases on Character and Element")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())