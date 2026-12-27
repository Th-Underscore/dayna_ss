"""Prompt assembly for DataSummarizer (T4 extraction). Subject routing guide, context restatement, nested-field retrievers, LLM value formatting, scene recap/events text, and _create_update_prompt.
"""
from __future__ import annotations

import json
import jsonc
import traceback
from typing import Any

from ...utils.helpers import (
    _ERROR,
    _INPUT,
    _RESET,
    _DEBUG,
    recursive_get,
    strip_underscore_keys,
    format_str_or_jinja,
)

from ...utils.schema_parser import (
    ParsedSchemaClass,
)
from ...utils.subject_names import (
    SUBJECTS,
    dynamic_option_fields,
    entries_of,
    live_referent_keys,
    referent_subject_keys,
    referent_targets,
)

from ...utils.data_expansion import _make_comments_inline

from ..formatted_data import FormattedData
from ...utils.log import log
from .parsing import _normalize_entry_name
from .turn import TurnCollaborator

if False:  # forward refs only
    pass


RESTATE_MAP_THRESHOLD_CHARS = 10000


# Referent-key list rendered in the branch-update prompt before it is relevance-gated.
_DYNAMIC_OPTIONS_CAP = 60
_FIELD_TYPES_CAP = 48


class Prompts(TurnCollaborator):
    """Prompt construction for every DataSummarizer LLM call."""

    def __init__(self, turn, inherit_defaults_from_parent, resolve_cross_branch_reference):
        super().__init__(turn)
        self._inherit_defaults_from_parent = inherit_defaults_from_parent
        self._resolve_cross_branch_reference = resolve_cross_branch_reference

    def _get_relevance_names(self, branch_name: str) -> set[str] | None:
        """Return the set of relevant entry names for a branch, or None if no
        relevance data is available (meaning: don't filter)."""
        try:
            ctx = self.summarizer.last.context[0]
            rel = ctx.relevant_entities
        except (AttributeError, IndexError, KeyError):
            return None
        if not rel:
            return None

        lower = branch_name.lower().rsplit(".", 1)[-1]
        if lower in rel:
            return set(rel[lower].keys())

        singular = lower.removesuffix("s")
        if singular in rel:
            return set(rel[singular].keys())

        return None

    def _new_entries_line(self, branch_name: str) -> str:
        """Names minted this turn that the prompt for `branch_name` can legally reference.

        Two sources, rendered as one block: this subject's own add_new mints (add_new
        runs before the per-entry update prompts inside a subject pass -- s153:
        add_new 21:03:11.531, first Character prompt 21:03:14.672) and whatever earlier
        subjects minted this turn. The second set is what makes cross-subject
        referencing possible without a subject reorder: processing order is the
        `subjects` map order, so subjects that run later already see earlier mints.

        Marked tentative because these entries were minted by an LLM query earlier in
        the same pass, not corroborated against the story yet.

        Returns "" when nothing was minted, so the template's {% if %} collapses the
        block and static prompts stay byte-identical.
        """
        own = self._turn_new_entry_names(branch_name)
        ledger = self.turn.turn_new_entries or {}
        root = branch_name.split(".")[0]
        others: dict[str, set[str]] = {}
        if isinstance(ledger, dict):
            for key, names in ledger.items():
                if key == root or not names:
                    continue
                cleaned = {n for n in names if isinstance(n, str)}
                if cleaned:
                    others[str(key)] = cleaned

        parts: list[str] = []
        if own:
            parts.append(self._format_name_list("New entries added this turn", own))
        for key in sorted(others):
            parts.append(
                self._format_name_list(f"New entries in {key} this turn (tentative)", others[key])
            )
        return "\n".join(parts)

    @staticmethod
    def _format_name_list(label: str, names: set[str], cap: int = 40) -> str:
        shown = sorted(names)
        truncated = len(shown) > cap
        shown = shown[:cap]
        suffix = f", ... ({len(names) - cap} more)" if truncated else ""
        return f"{label}: {', '.join(shown)}{suffix}"

    def _turn_new_entry_names(self, branch_name: str) -> set[str]:
        """Entry names recorded by add_new for `branch_name`'s subject, at any key granularity.

        `new_entry_names` is keyed by the branch the mint was attributed to, which varies
        (`characters.entries`, or a nested `knowledge.entries`), while the caller may hold
        `characters`, `characters.entries` or a full entry path. Matching on the subject
        root makes the lookup independent of that granularity.
        """
        ledger = self.turn.new_entry_names or {}
        if not isinstance(ledger, dict):
            return set()
        root = branch_name.split(".")[0]
        names: set[str] = set()
        for key, value in ledger.items():
            if str(key).split(".")[0] == root and value:
                names.update(n for n in value if isinstance(n, str))
        return names

    def _other_subject_entries(self, exclude_root: str) -> str:
        """Entry names tracked in the OTHER DSS subjects, for cross-subject dedup at mint time.

        Each subject's minting query only sees its own roster, so the same entity can be
        minted twice ("the gate guards" as both a character and a group). Only entry
        containers are walked: a top-level ``entries`` dict, or one level of nested
        dict-of-dict containers (events' scenes/beats/...) — singleton subjects are
        excluded because their values are not all dicts.
        """
        lines = []
        for subj_name, subj in (self.all_subjects_data or {}).items():
            if subj_name == exclude_root or not isinstance(subj, dict):
                continue
            containers = []
            entries = entries_of(subj) if subj.get("entries") else None
            if isinstance(entries, dict):
                containers.append((subj_name, entries))
            else:
                for sub_key, sub_val in subj.items():
                    if sub_key.startswith("_") or not isinstance(sub_val, dict) or not sub_val:
                        continue
                    if all(isinstance(v, dict) for k, v in sub_val.items() if not k.startswith("_")):
                        containers.append((f"{subj_name}.{sub_key}", sub_val))
            for label, container in containers:
                names = [k for k in container if not k.startswith("_")]
                if names:
                    lines.append(f"- {label}: " + ", ".join(names[:40]))
            if len(lines) >= 8:
                break
        return "\n".join(lines) or "(nothing tracked in other subjects yet)"

    def _branch_has_relevance_presence(self, branch_name: str) -> bool:
        """True if the branch's entity type has at least one entity in
        relevant_entities, or if no relevance data is available (fail-open)."""
        try:
            ctx = self.summarizer.last.context[0]
            rel = ctx.relevant_entities
        except (AttributeError, IndexError, KeyError):
            return True
        if not rel:
            return True
        lower = branch_name.lower().rsplit(".", 1)[-1]
        # "entries" is a branch suffix, not an entity type — use the parent
        if lower == "entries":
            lower = branch_name.lower().split(".")[0]
        if lower in rel:
            return len(rel[lower]) > 0
        # Entity type not tracked in the graph — fail-open
        return True

    def _scene_present_names(self, branch_name: str) -> set[str]:
        """Entry names physically present in the current scene (for roster marking).

        Distinct from _get_relevance_names (scene cast + graph extras): this is the
        strict cast, so the select-filter roster can mark who is actually on-stage
        instead of letting the model default to always-present POV characters.
        """
        try:
            ctx = self.summarizer.last.context[0]
            scene = ctx.scene_entities
        except (AttributeError, IndexError, KeyError):
            return set()
        if not scene:
            return set()
        lower = branch_name.lower()
        if lower.endswith(".entries"):
            lower = lower.rsplit(".", 1)[0]
        for key in (lower, lower.removesuffix("s"), f"{lower}s"):
            if key in scene:
                return set(scene[key])
        return set()

    def _cast_roster(self) -> str:
        """Retrieval-filtered entry roster for the cast subjects, with the authored
        `now.who` cast marked.

        Prompt templates get the same filtered roster the format templates render
        (`scene_entities`). The mark comes from `now.who` because scene_entities
        after assembly is the retrieved roster, not the authored cast.
        """
        try:
            ctx = self.summarizer.last.context[0]
        except (AttributeError, IndexError, KeyError):
            return ""
        who = SUBJECTS.scene_who(getattr(ctx, "current_scene", None) or {})
        scene_entities = getattr(ctx, "scene_entities", None) or {}
        lines: list[str] = []
        for desc in SUBJECTS.cast_subjects():
            names = sorted(str(n) for n in (scene_entities.get(desc.key) or []))
            if not names:
                continue
            cast = {
                _normalize_entry_name(item.get("name") if isinstance(item, dict) else item)
                for item in (who.get(desc.key, []) or [])
            }
            cast.discard("")
            rendered = [
                f"{n} (in current scene)" if _normalize_entry_name(n) in cast else n
                for n in names[:40]
            ]
            if len(names) > 40:
                rendered.append(f"... ({len(names) - 40} more)")
            lines.append(f"- {desc.key}: " + ", ".join(rendered))
        return "\n".join(lines)

    def _dynamic_options_block(self, schema_class) -> str:
        """Legal referent keys for every dynamic-options relationship field (11.6.6).

        The prompt side of the referent contract: the validator (Layer 4c) checks
        existence against ALL live keys; this only shows the keys the model is most
        likely to need. Full list while it is cheap; past the cap, graph-relevant keys
        first (entry order as tiebreak).
        """
        fields = dynamic_option_fields(schema_class)
        if not fields:
            return ""
        lines: list[str] = []
        for field_name, spec in fields.items():
            targets = referent_targets(spec)
            if not targets:
                continue
            live = live_referent_keys(self.all_subjects_data, self._turn_new_entries, targets)
            if not live:
                continue
            keys = sorted(live)
            total = len(keys)
            if total > _DYNAMIC_OPTIONS_CAP:
                relevant = set()
                for key in referent_subject_keys(spec):
                    relevant |= self._get_relevance_names(key) or set()
                keys = sorted(k for k in keys if k in relevant) + sorted(k for k in keys if k not in relevant)
                keys = keys[:_DYNAMIC_OPTIONS_CAP]
            more = f" ... ({total - len(keys)} more)" if total > len(keys) else ""
            lines.append(f"  {field_name}: {', '.join(keys)}{more}")
        if not lines:
            return ""
        return (
            "REFERENT KEYS — a relationship key MUST be one of these live entries "
            "(copy the key exactly; any other key is rejected):\n" + "\n".join(lines)
        )

    def _field_types_block(self, schema_class) -> str:
        """Declared path form per field of this entry's schema.

        The prompt-side twin of the Layer 2 container guard: `list` fields take an
        index or `-`, `map` fields take a name, `object` fields take a field name.
        Generated by walking the schema (`get_field_path_forms`), so the shape shown
        is always the class being edited -- the static prose can only give generic
        examples, and a wrong one (a map field offered as the list example) is what
        produced the `events.-` rejections in s164.
        """
        if schema_class is None:
            return ""
        try:
            forms = self.schema_parser.get_field_path_forms(schema_class)
        except Exception as e:
            log.debug(f"field path forms unavailable: {e}")
            return ""
        if not forms:
            return ""
        lines = [f"  {path}: {kind} -> {form}" for path, kind, form in forms]
        if len(lines) > _FIELD_TYPES_CAP:
            lines = lines[:_FIELD_TYPES_CAP] + [f"  ... ({len(forms) - _FIELD_TYPES_CAP} more)"]
        return (
            "FIELD PATHS — the declared shape of this entry's container and object fields "
            "(a list takes an index or '-' to append; a map takes a <key>, never '-' or an "
            "index; an unlisted field is a scalar and takes the bare field name):\n"
            + "\n".join(lines)
        )

    def _build_subject_routing_guide(self, subject_name: str) -> str:
        """Compose a dynamic routing block listing every subject and what belongs in each.

        Preprended to `new_entry_query_prompt_template` so the model routes new entities to
        the correct subject instead of dumping named people/beings into `elements`.
        Derived from the schema (`subjects` + `subject_routing`) — no hardcoded dispatch.
        """
        routing = getattr(getattr(self, "schema_parser", None), "subject_routing", None) or {}
        subjects = list((getattr(getattr(self, "schema_parser", None), "subjects", None) or {}).keys())
        lines = ["SUBJECT ROUTING — which kinds of new entries belong in which subject:"]
        for name in subjects:
            desc = routing.get(name)
            if not desc:
                continue
            marker = "  <<< YOU ARE NOW POPULATING THIS SUBJECT >>>" if name == subject_name else ""
            lines.append(f"- {name.upper()}: {desc} {marker}".rstrip())
        lines.append(
            "Route every new entity to its correct subject. In particular, never put a named "
            "person or a speaking/recurring being in elements — that belongs in characters — "
            "and never put an organization, committee, or crowd in elements — that belongs in groups."
        )
        return "\n".join(lines)

    def _context_restatement(
        self,
        formatted_data: FormattedData,
        branch_name: str,
        keys: list,
        marker_paths: tuple = (),
    ) -> str:
        """Whole-subject context block for a per-entry call, gated by config.

        The engine re-states the ENTIRE rendered subject map near the generation
        boundary so a small-active model knows exactly which data is in question
        (the same map already sits at the start of the prompt in the retrieval
        context — the re-statement is boundary-accentuation insurance against
        the lost-in-the-middle effect). But the block is O(whole map) and sits
        AFTER the per-call entry reference, so it is re-encoded on every call
        (never prefix-cached) and it pressures the context window, forcing
        history truncation in long runs.

        Config keys (summarizer.config):
          restate_map_context            "auto" (default) | "always" | "never"
          restate_map_threshold_chars    int, default RESTATE_MAP_THRESHOLD_CHARS

        auto: keep the full map while it is under the threshold (cheap
        boundary-accentuation insurance for small maps), else drop it and return
        a compact sibling roster (names only) so per-entry calls keep
        boundary-near cross-reference names for relationships.
        """
        config = getattr(self.summarizer, "config", None) or {}
        mode = config.get("restate_map_context", "auto")
        map_text = formatted_data.mark_field(*marker_paths) if marker_paths else formatted_data.mark_field(branch_name)

        if mode == "always":
            return f"\n\nCurrent context for '{branch_name}':\n{map_text}"
        if mode != "auto":
            return ""  # never: no boundary re-statement at all
        threshold = int(config.get("restate_map_threshold_chars", RESTATE_MAP_THRESHOLD_CHARS))
        if len(map_text) <= threshold:
            return f"\n\nCurrent context for '{branch_name}':\n{map_text}"
        # Dropped (map outgrew the budget): compact sibling roster. keys[:-1] is
        # the parent map path for per-entry calls (e.g. ["entries", "Evelyn"] ->
        # entries map), so the model keeps boundary-near cross-reference names.
        try:
            if len(keys) >= 2:
                parent = recursive_get(formatted_data.data, keys[:-1], default=None)
                if isinstance(parent, dict):
                    names = [str(k) for k in parent.keys() if not str(k).startswith("_")]
                    if names:
                        return "\n\nOther entries in this section:\n" + "\n".join(f"- {n}" for n in names)
        except Exception:
            pass
        return ""

    def _retrieve_nested_field(
        self,
        target_schema_class: ParsedSchemaClass,
        defaults_to_inherit: list[str] | None = None,
        do_inherit_triggers: bool = False,
        depth: int = -1,
    ):
        """
        Traverse alias-wrapped schema layers to locate and return the innermost schema field that holds the final (non-alias) schema type.

        Parameters:
            target_schema_class (ParsedSchemaClass): Starting schema class to traverse. Traversal proceeds through alias wrappers whose `. _field.type` is another `ParsedSchemaClass`.
            defaults_to_inherit (list[str] | None): Names of default attributes to inherit from parent schemas when creating effective intermediate schema copies; passed to `_inherit_defaults_from_parent`.
            do_inherit_triggers (bool): If True, merge trigger mappings from parent schemas into intermediate effective schema copies.
            depth (int): Maximum alias-wrapping levels to traverse. A value of -1 means no limit; a non-negative integer stops traversal after that many alias hops.

        Returns:
            ParsedSchemaField: The schema field object (`_field`) from the deepest inspected schema class (the field that holds the final schema type).
        """
        effective_child_schema = target_schema_class
        i = 0
        while (
            effective_child_schema.definition_type == "alias"
            and isinstance(effective_child_schema._field.type, ParsedSchemaClass)
            and effective_child_schema._field.type.definition_type == "alias"
        ):
            i += 1
            effective_child_schema = self._inherit_defaults_from_parent(
                effective_child_schema._field.type, effective_child_schema, defaults_to_inherit, do_inherit_triggers
            )
            if i == depth:
                break

        return effective_child_schema._field

    def _retrieve_nested_dataclass(
        self,
        target_schema_class: ParsedSchemaClass,
        defaults_to_inherit: list[str] | None = None,
        do_inherit_triggers: bool = False,
        depth: int = -1,
    ):
        """Recursively retrieve nested fields in a parent field, ending on the final schema field class.

        Example:
            ParsedSchemaClass(type='alias') -> ParsedSchemaClass(type='alias') -> ParsedSchemaClass(type='dataclass') => ParsedSchemaClass(type='dataclass')
        """
        effective_child_schema = target_schema_class
        i = 0
        while effective_child_schema.definition_type == "alias" and isinstance(
            effective_child_schema._field.type, ParsedSchemaClass
        ):
            i += 1
            effective_child_schema = self._inherit_defaults_from_parent(
                effective_child_schema._field.type, effective_child_schema, defaults_to_inherit, do_inherit_triggers
            )
            if i == depth:
                break

        return effective_child_schema

    def _format_for_llm(self, value: Any, max_length: int = 2000) -> str:
        """Format a value for inclusion in LLM prompts.

        Args:
            value: The value to format
            max_length: Maximum length before truncation

        Returns:
            Formatted string representation
        """
        if value is None:
            return "N/A"

        if isinstance(value, dict):
            lines = []
            for k, v in value.items():
                if isinstance(v, (dict, list)):
                    v_str = json.dumps(v, indent=2)[:200]
                else:
                    v_str = str(v)
                lines.append(f"- {k}: {v_str}")
            result = "\n".join(lines) if lines else "Empty"
        elif isinstance(value, list):
            if not value:
                return "Empty"
            # Format list items
            lines = []
            for i, item in enumerate(value[:20]):  # Limit to 20 items
                if isinstance(item, dict):
                    lines.append(f"[{i}]: {json.dumps(item, indent=2)[:150]}...")
                else:
                    lines.append(f"[{i}]: {str(item)}")
            result = "\n".join(lines)
            if len(value) > 20:
                result += f"\n... and {len(value) - 20} more items"
        else:
            result = str(value)

        # Truncate if too long
        if len(result) > max_length:
            result = result[:max_length] + "..."

        return result

    def _extract_cross_branch_references(self, template: str) -> list[str]:
        """Extract all {subjects.X.Y.Z} references from a template string.

        Args:
            template: The template string to scan

        Returns:
            List of reference strings found (including curly braces)
        """
        import re
        pattern = r'\{subjects\.[^}]+\}'
        return re.findall(pattern, template)

    def _resolve_current_message_node(self) -> str:
        """Message node of the just-finished exchange, from the REAL history.

        Message nodes are 1-indexed; the engine's canonical "current message
        index" is ``len(real_history) * 2`` (same convention as
        ``new_scene_start_node`` in prepare_context and ``_scene_start_message``
        in summarize_latest_state), so message-node comparisons stay consistent.
        The old code derived the node from ``custom_state['history']['internal']``
        — the ARTIFICIAL retrieval-context list (bounded to the rolling window,
        ~6-8 pairs), which capped message nodes at ~16 regardless of the true
        story length. Falls back to that legacy derivation only for construction
        sites that don't pass ``real_history``.
        """
        if getattr(self, "real_history", None):
            return f"{len(self.real_history) * 2}_1_1"
        internal = self.custom_state.get("history", {}).get("internal", []) or []
        return f"{len(internal) * 2}_1_1"

    def _scene_recap_text(self, max_msgs: int = 12) -> str:
        """Plain numbered listing of the most recent exchanges — the aggregated
        'what happened this scene' recap used by scene-aggregation (Type 2)
        schema prompts. Only rendered when a template references {{ scene_recap }}.
        """
        state = self.custom_state or {}
        name1 = state.get("name1", "user")
        name2 = state.get("name2", "assistant")
        # The REAL message history is the truth for a story recap (each entry is
        # a [user, assistant] pair). The custom_state internal history is the
        # artificial retrieval-context list — bounded to the rolling window and
        # (in enumerated mode) laced with "What are the relevant characters?"
        # Q&A pairs — so it only serves as a legacy fallback for construction
        # sites that don't pass real_history.
        real = getattr(self, "real_history", None)
        if real:
            lines = []
            shown = 0
            for pair in real[-max_msgs:]:
                if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                    continue
                u, a = str(pair[0] or "").strip(), str(pair[1] or "").strip()
                if u in ("", "<|BEGIN-VISIBLE-CHAT|>"):
                    continue
                shown += 1
                lines.append(f"{shown}. {name1}: {u}")
                if a:
                    lines.append(f"   {name2}: {a}")
            return "\n".join(lines) if lines else "(no prior messages yet)"
        internal = (state.get("history", {}) or {}).get("internal", []) or []
        if not internal:
            return "(no prior messages yet)"
        pairs = []
        i = 0
        while i < len(internal):
            u = internal[i]
            a = internal[i + 1] if i + 1 < len(internal) else ""
            def _txt(m):
                if isinstance(m, (list, tuple)) and len(m) >= 2:
                    return str(m[1])
                return str(m)
            pairs.append((_txt(u), _txt(a)))
            i += 2
        lines = []
        for idx, (u, a) in enumerate(pairs[-max_msgs:]):
            lines.append(f"{idx + 1}. {name1}: {u}")
            if a.strip():
                lines.append(f"   {name2}: {a}")
        return "\n".join(lines)

    def _scene_events_text(self, max_entries: int = 12) -> str:
        """Compact rendering of the events store (scenes/crucial events/offscreen
        events/chapters) for scene-aggregation (Type 2) schema prompts.
        Only rendered when a template references {{ scene_events }}.
        """
        events = self.all_subjects_data.get(SUBJECTS.archive_key(), {})
        if not isinstance(events, dict):
            return "(no events recorded yet)"
        sections = []
        for key in ("offscreen", "scenes", "beats", "chapters"):
            d = events.get(key)
            if not isinstance(d, dict) or not d:
                continue
            entries = []
            for name, ev in list(d.items())[:max_entries]:
                if isinstance(ev, dict):
                    summary = str(ev.get(SUBJECTS.archive_field("text", ["summary"])[0], "") or "")
                    entries.append(f"- {name}: {summary}" if summary else f"- {name}")
                # else:
                #     entries.append(f"- {name}")
            if entries:
                sections.append(f"=== {key} ===\n" + "\n".join(entries))
        return "\n\n".join(sections) if sections else "(no events recorded yet)"

    def _create_update_prompt(
        self,
        item_name: str,
        field_name: str,
        formatted_data: FormattedData,
        prompt_template_str: str,
        target_schema_or_type: ParsedSchemaClass | type | None = None,
        entry_name: str | None = None,
        keys: list = [],
        indent: int | str | None = None,
        **kwargs: str,
    ) -> str:
        """Create a prompt for updating or generating data using a specific template string.

        Args:
            item_name (str): Name of the item/branch being processed (e.g., "CharacterName", "characters").
            field_name (str): Name of the specific field if applicable.
            formatted_data (FormattedData): Formatted data object for context.
            prompt_template_str (str): The prompt template string.
            target_schema_or_type (ParsedSchemaClass | type, optional): The schema definition or type hint relevant to what the prompt is asking to generate or update.
            entry_name (str, optional): The name of a new entry being generated (e.g. a new character's name).
            keys (list, optional): Path keys to the current data.
            indent (int | str, optional): Indentation for JSON stringification. Defaults to None.
            kwargs (str, optional): Additional keyword arguments to include when formatting.

        Returns:
            out (str): The generated prompt string.
        """
        current_value = None
        path_to_value = []
        if keys:
            path_to_value.extend(keys)
        if field_name and not field_name.startswith("{"):  # Avoid treating placeholder as key
            path_to_value.append(field_name)

        if path_to_value:
            current_value = recursive_get(formatted_data.data, path_to_value, default=None)
        elif formatted_data is not None:
            # A subject-root branch prompt passes no keys or field: the branch
            # data is the whole formatted payload (value rendered null otherwise).
            current_value = formatted_data.data

        # Filter branch entries by entity graph relevance (data structure unchanged,
        # only the set of entries shown to the LLM is narrowed). The filter only
        # applies to a MAP of entries: a per-entry dict's keys are field names,
        # which never intersect the entry-name relevance set, and filtering it
        # would strip the entry down to its underscore keys -- the LLM would then
        # rewrite description/status from the exchange alone, paraphrasing the
        # stored detail away (measured as the write-side half of early-detail
        # decay in the s615/s616 A/B runs).
        if current_value is not None and isinstance(current_value, dict):
            rel_names = self._get_relevance_names(item_name)
            if rel_names is not None and rel_names:
                filtered = {
                    k: v for k, v in current_value.items()
                    if k.startswith("_") or k in rel_names
                }
                if 0 < len(filtered) < len(current_value) and (set(filtered) & rel_names):
                    log.info(f"{_DEBUG}Filtered '{item_name}': {len(current_value)} → {len(filtered)} entries (graph relevance){_RESET}")
                    current_value = filtered

        schema_snippet_str = ""
        example_json_str = ""
        branch_list_str = ""
        enum_constraints = []

        target_name = ""

        if target_schema_or_type:
            target_name: str = getattr(target_schema_or_type, "name", str(target_schema_or_type))
            log.info(f"{_INPUT}Generating schema snippet and example JSON for {target_name}{_RESET}")
            try:
                schema_snippet_str = lambda: json.dumps(
                    strip_underscore_keys(self.schema_parser.get_relevant_json_schema_definitions(target_schema_or_type)), indent=2
                )
                example_json_str = lambda: _make_comments_inline(jsonc.dumps(
                    strip_underscore_keys(self.schema_parser.generate_example_json(target_schema_or_type)),
                    indent=2,
                    comments=strip_underscore_keys(self.schema_parser.generate_example_json_comments(target_schema_or_type)),
                ))
                enum_constraints = lambda: self.schema_parser.get_enum_constraints(target_schema_or_type)
            except Exception as e:
                log.error(f"{_ERROR}Error generating schema snippet or example JSON for {target_name}: {e}{_RESET}")
                traceback.print_exc()

        if formatted_data:
            branch_data = recursive_get(formatted_data.data, keys, default=None)
            if isinstance(branch_data, dict):
                rel_names = self._get_relevance_names(item_name)
                if rel_names is not None and rel_names:
                    branch_data = {
                        k: v for k, v in branch_data.items()
                        if k.startswith("_") or k in rel_names
                    }
            existing_keys = list(branch_data.keys()) if isinstance(branch_data, dict) else []
            scene_present = self._scene_present_names(item_name)
            scene_lower = {n.lower() for n in scene_present}
            if existing_keys:
                branch_list_str = lambda: "\n".join(
                    f"- {k} (in current scene)" if k.lower() in scene_lower else f"- {k}"
                    for k in existing_keys
                )
            else:
                list_template_key = f"{item_name}_list"
                if target_schema_or_type and hasattr(target_schema_or_type, "defaults"):
                    declared = target_schema_or_type.defaults.get("list_template")
                    if declared:
                        list_template_key = declared
                branch_list_str = lambda: FormattedData(formatted_data.data, list_template_key).st or "The list is empty! Maybe add some items?"

        state = self.summarizer.last.state
        current_message_node = self._resolve_current_message_node()

        format_kwargs = {
            "schema_class": target_name,
            "branch_name": item_name,
            "item_name": item_name,
            "field_name": field_name,
            "value": current_value,
            "keys": keys or [],
            "schema_snippet": schema_snippet_str,
            "example_json": example_json_str,
            "enum_constraints": enum_constraints,
            "dynamic_options": lambda: self._dynamic_options_block(target_schema_or_type),
            "field_types": lambda: self._field_types_block(target_schema_or_type),
            "branch_list": branch_list_str,
            "other_branch_lists": lambda: self._other_subject_entries(item_name.split(".")[0]),
            "new_entries": lambda: self._new_entries_line(item_name),
            "cast_roster": lambda: self._cast_roster(),
            "user_input": self.user_input,
            "output": self.output,
            "exchange": lambda: self.summarizer.format_dialogue(self.custom_state, [[self.user_input, self.output]], len(getattr(self, "real_history", None) or [])),
            "scene_recap": lambda: self._scene_recap_text(),
            "scene_events": lambda: self._scene_events_text(),
            "{user}": state["name1"],
            "{char}": state["name2"],
            "name1": state["name1"],
            "name2": state["name2"],
            "current_message_node": current_message_node,
            "subjects": self.all_subjects_data,
            **kwargs,
        }

        # Resolve cross-branch references ({subjects.X.Y.Z})
        cross_refs = self._extract_cross_branch_references(prompt_template_str)
        for ref in cross_refs:
            resolved_value = self._resolve_cross_branch_reference(ref)
            ref_key = ref.strip("{}")
            format_kwargs[ref_key] = resolved_value
            ref_key_compat = ref_key.replace(".", "_")
            format_kwargs[ref_key_compat] = resolved_value

        if entry_name is not None:
            format_kwargs["entry_name"] = entry_name

        try:
            return format_str_or_jinja(prompt_template_str, **format_kwargs)
        except KeyError as e:
            log.info(
                f"{_ERROR}Missing key in prompt template formatting: {e}. Template: '{prompt_template_str}', Args: {format_kwargs}{_RESET}"
            )
            return f"Update field '{field_name}' for item '{item_name}'. Current value: {current_value}"
