"""Typed, validated view of the DSS configuration file.

``ConfigDict`` stays a plain mapping (the engine reads it with ``.get()`` and
``[]``) but knows the type and default of every key it recognises: a known key
with the wrong type is reported and replaced by its default, and a key the
engine does not know is reported and passed through untouched, so a hand-edited
``dss_config.json`` keeps working across schema changes.
"""

from __future__ import annotations

from typing import Any
from .log import log


# key -> (type, default). Types are the accepted value types; ``None`` means
# "any type" (free-form parameter dicts).
SPEC: dict[str, tuple[type | tuple[type, ...] | None, Any]] = {
    "retrieval_mode": (str, "passive"),
    "message_mode": (str, "enumerated"),
    "retrieval_placement": (str, "prompt_start"),
    "history_placement": (str, "system"),
    "instr_focus": (str, "none"),
    "max_tool_calls_per_turn": (int, 5),
    "max_subject_workers": (int, 3),
    "max_scene_part_messages": (int, 12),
    "min_scene_part_messages": (int, 4),
    "checkpoint_interval": (int, 30),
    "demote_after_scenes": (int, 6),
    "rag_anchor_count": (int, 5),
    # Last-resort ceiling on the serialized retrieved subjects; 0 disables it.
    "context_budget_chars": (int, 0),
    "rolling_window": (int, 6),
    "rolling_summary_max_chars": (int, 320),
    "rolling_summaries": (int, 0),
    "instr_mode": (int, 0),
    "do_instr": (bool, False),
    "embed_full_schema": (bool, False),
    "include_schema_descriptions": (bool, True),
    "freeze_scene_prefix": (bool, False),
    "persist_message_index_copies": (bool, True),
    "tool_call_stopping_strings": (list, ["UNCHANGED", "NO_UPDATE"]),
    "default_summarization_params": (dict, {"max_length": 150}),
    "custom_reply_parameters": (dict, {}),
    "custom_instr_prompt_parameters": (dict, {}),
}


def _type_name(spec_type) -> str:
    if isinstance(spec_type, tuple):
        return "/".join(t.__name__ for t in spec_type)
    return spec_type.__name__ if spec_type is not None else "any"


class ConfigDict(dict):
    """Mapping with per-key type validation, defaults and unknown-key pass-through."""

    def __init__(self, values: dict | None = None, *, name: str = "dss_config.json"):
        super().__init__()
        self._name = name
        self._unknown: set[str] = set()
        for key, value in (values or {}).items():
            self[key] = value
        for key, (_types, default) in SPEC.items():
            if key not in self:
                super().__setitem__(key, default)

    def __setitem__(self, key: str, value: Any) -> None:
        spec = SPEC.get(key)
        if spec is None:
            if key not in self._unknown:
                self._unknown.add(key)
                log.warning(f"[config] Unknown key '{key}' in {self._name}; passing it through unchanged.")
            super().__setitem__(key, value)
            return
        types, default = spec
        if types is not None and not isinstance(value, types):
            log.warning(
                f"[config] '{key}' in {self._name} must be {_type_name(types)}, "
                f"got {type(value).__name__}; using the default ({default!r})."
            )
            value = default
        super().__setitem__(key, value)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def unknown_keys(self) -> set[str]:
        """Keys present in the file that the engine does not recognise."""
        return set(self._unknown)
