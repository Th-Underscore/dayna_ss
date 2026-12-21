"""Schema-derived subject keys.

The schema's top-level ``subjects`` map (subject key -> struct name) is the
single source of truth for subject keys. The engine refers to subjects by role,
so a key rename in ``subjects_schema.json`` propagates without touching call
sites. Roles default to their own name, so an unconfigured registry behaves
exactly like the literals it replaces.
"""

from __future__ import annotations

from dataclasses import dataclass

# role -> struct name declared as the value in the schema's `subjects` map
_ROLE_STRUCTS: dict[str, str] = {
    "characters": "Characters",
    "groups": "Groups",
    "elements": "Elements",
    "events": "Events",
    "arcs": "Arcs",
    "knowledge": "Knowledge",
    "current_scene": "CurrentScene",
    "general_info": "GeneralInfo",
}


# The roles the engine refers to subjects by; each binds to a subject key.
ROLES: tuple[str, ...] = tuple(_ROLE_STRUCTS)


@dataclass
class SubjectNames:
    characters: str = "characters"
    groups: str = "groups"
    elements: str = "elements"
    events: str = "events"
    arcs: str = "arcs"
    knowledge: str = "knowledge"
    current_scene: str = "current_scene"
    general_info: str = "general_info"

    def configure(self, subjects_map: dict[str, str] | None,
                  subject_roles: dict[str, str] | None = None,
                  subject_entries: dict[str, str] | None = None) -> "SubjectNames":
        """Rebind every role from a schema's `subject_roles` map (role -> subject
        key); without one, fall back to matching struct names in `subjects`.
        Roles absent from the map fall back to their own name, so a previous
        binding never leaks."""
        _STRUCTS.clear()
        _STRUCTS.update(subjects_map or {})
        _ENTRIES.clear()
        _ENTRIES.update(subject_entries or {})
        if subject_roles:
            for role in _ROLE_STRUCTS:
                key = subject_roles.get(role)
                setattr(self, role, key if key in (subjects_map or {}) else role)
            return self
        key_by_struct = {struct: key for key, struct in (subjects_map or {}).items()}
        for role, struct in _ROLE_STRUCTS.items():
            setattr(self, role, key_by_struct.get(struct, role))
        return self


    def mapping(self) -> dict[str, str]:
        """role -> subject key for every known role."""
        return {role: getattr(self, role) for role in ROLES}

    def default_structs(self) -> dict[str, str]:
        """subject key -> struct name for the default roles (fallback when the
        schema's subjects map is unavailable)."""
        return {getattr(self, role): struct for role, struct in _ROLE_STRUCTS.items()}


_STRUCTS: dict[str, str] = {}      # subject key -> container struct name
_ENTRIES: dict[str, str] = {}      # subject key -> entry struct name


def struct_for(name: str) -> str:
    """Container struct name for a subject key or entity type.

    Resolves a declared subject key to its struct, an entry/entity type to its
    declared struct, and falls back to ``name.capitalize()``.
    """
    if name in _STRUCTS:
        return _STRUCTS[name]
    for key, entry in _ENTRIES.items():
        if entry.lower() == name.lower():
            return entry
    return name.capitalize()


def entry_struct_for(subject_key: str) -> str:
    """Entry struct name for a subject key; falls back to struct_for(key)."""
    return _ENTRIES.get(subject_key) or struct_for(subject_key)


SUBJECTS = SubjectNames()


def configure_subject_names(subjects_map: dict[str, str] | None,
                            subject_roles: dict[str, str] | None = None,
                            subject_entries: dict[str, str] | None = None) -> SubjectNames:
    """Bind the process-wide registry to a schema's `subjects` / `subject_roles`
    / `subject_entries` maps."""
    return SUBJECTS.configure(subjects_map, subject_roles, subject_entries)
