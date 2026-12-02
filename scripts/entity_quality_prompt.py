"""Insert entity-quality gates into the new_entry_query_prompt_template of the entity maps.

The minting query previously asked only whether an entity was "mentioned or implied",
so prose descriptors ("the person with fresh boot prints"), presences ("something
shifting, heavy, and alive"), crowds, and duplicate identities were all minted as
entries and then consumed apply_updates budget every turn.
"""

import collections
import json

PATH = "user_data/example/schemas/subjects_schema_sceneagg.json"

BLOCKS = {
    "CharacterMap": (
        "WHAT QUALIFIES: An entry must be a distinct, re-identifiable individual that could appear in the story again — "
        "a named person, a stable designation (\"the Examiner\", \"the gate warden\"), or an unnamed person who interacts "
        "directly with a named character and could reappear. Never mint descriptive clauses standing in for an unnamed "
        "person (\"the person with fresh boot prints\"), sensations or presences (\"something shifting, heavy, and alive\"), "
        "crowds or aggregates (\"the hundred applicants\"), factions (those belong in groups), or objects (those belong in elements).\n"
        "DUPLICATES: Check the existing list first — if this individual is already tracked there under any name, add nothing."
    ),
    "ElementMap": (
        "WHAT QUALIFIES: An element must be a concrete, re-identifiable thing that could be referenced again — a creature, "
        "location, item, or resource. An unnamed element gets a descriptive title only when it is a stable object worth "
        "tracking (\"Grey Ring-Glass\", \"The Abandoned Service Tunnel\"); never a transient impression or ambient texture "
        "(\"something shifting, heavy, and alive\" is a presence, not a thing).\n"
        "DUPLICATES: Check the existing list first — if this thing is already tracked there under any name or title, add nothing."
    ),
    "GroupMap": (
        "WHAT QUALIFIES: A group must be a re-identifiable collective that could be referenced again — a named faction, an "
        "organized crowd, a recurring band. Do not mint an ad-hoc incidental pairing or a crowd witnessed once "
        "(\"the two figures at the far end\") unless it is named or recurs.\n"
        "DUPLICATES: Check the existing list first — if this collective is already tracked there under any name, add nothing."
    ),
}


def main():
    raw = open(PATH, encoding="utf-8").read()
    data = json.loads(raw, object_pairs_hook=collections.OrderedDict)
    defs = data["definitions"]

    for name, block in BLOCKS.items():
        template = defs[name]["defaults"]["new_entry_query_prompt_template"]
        assert template.count("\nNAME EXACTLY:") == 1, name
        if "WHAT QUALIFIES" in template:
            print(f"{name}: already patched, skipping")
            continue
        defs[name]["defaults"]["new_entry_query_prompt_template"] = template.replace(
            "\nNAME EXACTLY:", "\n" + block + "\n\nNAME EXACTLY:"
        )
        print(f"{name}: inserted {len(block)} chars")

    out = json.dumps(data, ensure_ascii=False, indent=2)
    assert json.loads(out) == data
    open(PATH, "w", encoding="utf-8").write(out)
    print("written:", len(out), "bytes")


if __name__ == "__main__":
    main()