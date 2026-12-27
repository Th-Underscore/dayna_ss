"""LLM update parsing and application (T4 extraction). Gate checks, branch queries/full updates, field-update generation and application.
"""
from __future__ import annotations

import copy
import json
import traceback
from typing import Any

from ...utils.helpers import (
    _ERROR,
    _SUCCESS,
    _INPUT,
    _GRAY,
    _HILITE,
    _BOLD,
    _RESET,
    _WARNING,
    split_keys_to_list,
    recursive_set,
    recursive_get,
    merge_underscore_preserve,
    coerce_container_types,
    strip_thinking,
    strip_response,
    strip_underscore_keys,
)

from ...runtime import check_stop, StopRequested

from ...utils.schema_parser import (
    ParsedSchemaClass,
    ParsedSchemaField,
)

from ..formatted_data import FormattedData

from .parsing import (
    _normalize_entry_name,
    _resolve_path_keys,
    _retarget_value,
    _is_negative_verdict,
    _tolerant_json_loads,
    _is_schema_echo,
    resolve_live_referent,
    prune_unresolvable_referents,
)
from ...utils.log import log
from ...utils.subject_names import (
    SUBJECTS,
    dynamic_option_fields,
    live_referent_keys,
    nearest_referents,
    referent_subject_keys,
    referent_targets,
)
from .turn import TurnCollaborator


if False:  # forward refs only
    pass


class Updates(TurnCollaborator):
    """Gate checks, branch queries, full updates and validated entry generation."""

    def __init__(self, turn, prompts, get_effective_setting, parse_llm_field_updates):
        super().__init__(turn)
        self._prompts = prompts
        self._get_effective_setting = get_effective_setting
        self._parse_llm_field_updates = parse_llm_field_updates

    _HISTORY_CAP = 20
    _MAX_ENTRY_REMOVALS = 20

    def _record_history(self, data: dict, path_str: str, old_value, new_value):
        """Append a change record to the entry's private _history list.

        Compacts per-path: when a path exceeds the cap, the oldest entries
        collapse into a single sentinel. The traversal never touches _history
        because it iterates schema-defined fields, not raw dict keys.
        """
        if "_history" not in data:
            data["_history"] = []
        hist = data["_history"]
        hist.append({"path": path_str, "old": old_value, "new": new_value})
        # Compact: count entries for this path, collapse oldest if over cap
        count = sum(1 for h in hist if h.get("path") == path_str)
        if count > self._HISTORY_CAP:
            # Find entries for this path, keep newest N, collapse the rest
            path_entries = [i for i, h in enumerate(hist) if h.get("path") == path_str]
            excess = count - self._HISTORY_CAP
            to_remove = path_entries[:excess]
            for idx in sorted(to_remove, reverse=True):
                del hist[idx]
            # Insert a compacted sentinel at the position of the first removed
            sentinel = {"path": path_str, "old": None, "new": f"[compact: {excess} earlier change(s)]"}
            hist.insert(to_remove[0] if to_remove[0] < len(hist) else len(hist), sentinel)

    def _perform_gate_check(
        self,
        branch_name: str,
        template: str,
        schema_class: ParsedSchemaClass,
        formatted_data: FormattedData,
        keys: list
    ) -> bool:
        """
        Decides whether a branch should be processed by asking the LLM a gate-check question.
        
        If the rendered gate-check prompt is empty or missing, this function defaults to allowing processing. It sends the prompt to the LLM and treats a stop reason of `"NO"` or `"UNCHANGED"`, a response that begins with `"NO"`, or any response containing `"UNCHANGED"` as a decision to skip the branch; all other responses are treated as a decision to process the branch.
        
        Returns:
            `true` if the branch should be processed, `false` otherwise.
        """
        gate_check_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",  # Not a sub-field, but the branch itself
            formatted_data=formatted_data,
            prompt_template_str=template,
            target_schema_or_type=schema_class,
            keys=keys,
        )

        if not gate_check_prompt:
            return True

        log.info(f"{_GRAY}Performing gate check for '{branch_name}'...{_RESET}")

        pm = self._phase_manager
        phase_id = branch_name.lower().replace(" ", "_")

        # Contextualize the prompt
        gate_check_full_prompt = gate_check_prompt + self._prompts._context_restatement(formatted_data, branch_name, keys)

        current_custom_state = self.custom_state or {}
        stopping_strings = ["NO", "UNCHANGED", "YES"]

        llm_response_text, stop_reason = self.summarizer.generate_with_sse(
            prompt=gate_check_full_prompt,
            state=current_custom_state,
            phase_id=phase_id,
            step_id="perform_gate_check",
            history_path=self.history_path,
            stopping_strings=stopping_strings,
            match_prefix_only=True,
        )

        try:
            check_stop()
        except StopRequested:
            pm.done_step(phase_id, "perform_gate_check", "Stopped")
            return False

        llm_response_text = strip_thinking(llm_response_text).strip()
        stop_reason = stop_reason.upper() if stop_reason else ""

        log.info(f"{_GRAY}Gate check response for '{branch_name}': '{llm_response_text}'. Stop: '{stop_reason}'{_RESET}")

        pm.update_step(phase_id, "perform_gate_check", f"LLM response: {llm_response_text}")

        def _is_negative(text: str, stop: str) -> bool:
            return stop in ("NO", "UNCHANGED") or text.upper().startswith("NO") or "UNCHANGED" in text.upper()

        def _is_affirmative(text: str, stop: str) -> bool:
            return stop == "YES" or text.upper().startswith("YES")

        def _record(result: bool) -> bool:
            if result:
                log.info(f"{_INPUT}Gate check for '{branch_name}' returned YES. Proceeding.{_RESET}")
                pm.done_step(phase_id, "perform_gate_check", f"Gate: PASSED\nResponse: {llm_response_text}")
            else:
                log.info(f"{_INPUT}Gate check for '{branch_name}' returned NO/UNCHANGED. Skipping branch.{_RESET}")
                pm.done_step(phase_id, "perform_gate_check", f"Gate: FAILED\nResponse: {llm_response_text}")
            return result

        # 1. Clear verdict
        if _is_negative(llm_response_text, stop_reason):
            return _record(False)
        if _is_affirmative(llm_response_text, stop_reason):
            return _record(True)

        # 2. Non-verdict (e.g. story continuation instead of an answer): one
        #    bounded retry with a strict re-frame before falling back to the
        #    fail-open default (matches the pre-existing YES-on-anything default,
        #    so the A2 no-freeze property is preserved).
        log.info(f"{_GRAY}Gate check for '{branch_name}' returned a non-verdict; retrying once.{_RESET}")
        pm.update_step(phase_id, "perform_gate_check", "Non-verdict; retrying with strict re-frame")
        retry_prompt = (
            gate_check_full_prompt
            + "\n\nYour previous response was not a valid verdict.\n"
              "This is a memory-management decision, not a story continuation. "
              "Do NOT write fiction. Re-read the question above and respond with exactly YES or NO."
        )
        retry_text, retry_reason = self.summarizer.generate_with_sse(
            prompt=retry_prompt,
            state=current_custom_state,
            phase_id=phase_id,
            step_id="perform_gate_check",
            history_path=self.history_path,
            stopping_strings=stopping_strings,
            match_prefix_only=True,
        )
        try:
            check_stop()
        except StopRequested:
            pm.done_step(phase_id, "perform_gate_check", "Stopped")
            return False
        retry_text = strip_thinking(retry_text).strip()
        retry_reason = retry_reason.upper() if retry_reason else ""
        log.info(f"{_GRAY}Gate check retry for '{branch_name}': '{retry_text}'. Stop: '{retry_reason}'{_RESET}")
        if _is_negative(retry_text, retry_reason):
            return _record(False)

        # 3. Default to YES (process the branch)
        return _record(True)

    def _perform_full_branch_update(
        self,
        branch_name: str,
        data: dict,
        template: str,
        formatted_data: FormattedData,
        schema_class: ParsedSchemaClass,
        keys: list
    ) -> bool:
        """
        Request the LLM to produce a complete replacement for the branch's dictionary and apply it when the result differs.
        
        Returns:
            True if the branch was updated or a valid identical dictionary was returned, False otherwise.
        """
        log.info(f"{_INPUT}Attempting direct update for branch '{branch_name}'...{_RESET}")

        # We expect the LLM to return the entire dictionary/object
        updated_branch_data = self._generate_field_update(
            item_name_prefix=branch_name,
            field_name="",
            current_value=data,
            formatted_data=formatted_data,
            prompt_template_str=template,
            expected_type=dict,  # Full update expects a dict structure
            target_schema_or_type=schema_class,
            keys=keys,
            context_marker_path_override=branch_name,
        )

        try:
            check_stop()
        except StopRequested:
            return False

        if (
            data is not None
            and updated_branch_data is not None
            and isinstance(updated_branch_data, dict)
            and updated_branch_data is not data
        ):
            # Simple equality check to see if it actually changed (set a flag instead?)
            if updated_branch_data != data:
                log.info(f"{_SUCCESS}Applying direct branch update to '{branch_name}'.{_RESET}")
                data.update(merge_underscore_preserve(updated_branch_data, data))
                return True
            else:
                log.info(f"{_GRAY}Direct branch update for '{branch_name}' resulted in identical data.{_RESET}")
                return True  # Returned valid data, just no change needed. Stop recursion.

        elif updated_branch_data is None:
            log.info(f"{_ERROR}Direct branch update for '{branch_name}' returned None.{_RESET}")
            return False  # Failed, maybe try recursion?

        return False

    def _perform_branch_query(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        query_template: str,
        update_template: str,
        schema_class: ParsedSchemaClass,
        keys: list,
        skip_query: bool = False
    ):
        """
        Query a branch to determine whether it needs updates and, if so, request a list of field changes from the LLM and apply those updates to the branch data.
        
        This function performs three high-level steps:
        1. Ask the LLM (using query_template) whether the branch contains changes.
        2. If changes are indicated, request a list of updates (path, value) using update_template.
        3. Parse the LLM response and apply each update to `data` relative to this branch.
        
        Parameters:
            branch_name (str): Logical name of the branch being queried (used in prompts and phase IDs).
            data (dict): The branch's data structure to be modified in-place by applied updates.
            formatted_data (FormattedData): Contextual, pre-formatted representation of the branch used to build prompts.
            query_template (str): Prompt template used to ask whether changes exist for this branch.
            update_template (str): Prompt template used to request the list of field updates when changes are detected.
            schema_class (ParsedSchemaClass): Schema metadata used to build and validate prompts and examples.
            keys (list): Path keys identifying this branch within the larger data structure (used when constructing prompts).
        """
        # --- Step 1: Query ---
        branch_query_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",
            formatted_data=formatted_data,
            prompt_template_str=query_template,
            target_schema_or_type=schema_class,
            keys=keys,
        )

        if not branch_query_prompt:
            return True

        phase_id = branch_name.lower().replace(" ", "_")
        pm = self._phase_manager

        if skip_query:
            # Update-only: skip the separate "does it need updates?" pre-query and go
            # straight to the self-detecting update call. The branch update template
            # already supports NO_UPDATES_REQUIRED, so this halves the per-entry cost
            # (query + update -> one call) with no behavior loss — the pre-query
            # returns YES almost every turn in a live story, so it is pure overhead.
            return self._branch_update_only(
                branch_name, data, formatted_data, update_template, schema_class, keys, phase_id, pm
            )

        log.info(f"{_GRAY}Querying LLM: Does branch '{branch_name}' need updates?{_RESET}")
        pm.start_step(phase_id, "query_changes", "Checking for changes...")

        branch_query_full_prompt = branch_query_prompt + self._prompts._context_restatement(formatted_data, branch_name, keys)

        current_custom_state = self.custom_state or {}
        query_stopping_strings = ["NO", "UNCHANGED", "YES"]

        llm_response_text, stop_reason = self.summarizer.generate_with_sse(
            prompt=branch_query_full_prompt,
            state=current_custom_state,
            phase_id=phase_id,
            step_id="query_changes",
            history_path=self.history_path,
            stopping_strings=query_stopping_strings,
            match_prefix_only=True,
        )

        try:
            check_stop()
        except StopRequested:
            pm.done_step(phase_id, "query_changes", "Stopped")
            return True

        llm_response_text = strip_thinking(llm_response_text).strip()
        stop_reason = stop_reason.upper() if stop_reason else ""

        log.info(f"{_GRAY}Query branch '{branch_name}' response: '{llm_response_text}'. Stop: '{stop_reason}'{_RESET}")

        pm.done_step(phase_id, "query_changes", f"Response: {llm_response_text}")

        # Check if negative response (NO / UNCHANGED / NO_UPDATES_REQUIRED / bare "n").
        # The templates demand variants of these tokens; treating them all as a
        # negative skips the wasted apply_updates call.
        neg = llm_response_text.upper().strip().rstrip(".!")
        negative = (
            not neg
            or stop_reason in ["NO", "UNCHANGED"]
            or neg in ["NO", "UNCHANGED", "N"]
            or neg.startswith("NO")
            or "NO_UPDATES_REQUIRED" in neg
        )
        if negative:
            pm.update_step(phase_id, "query_changes", "No changes needed")
            log.info(f"{_INPUT}Skipping updates for branch '{branch_name}' (query returned negative).{_RESET}")
            return False

        pm.update_step(phase_id, "query_changes", "Changes detected, requesting details...")
        pm.start_step(phase_id, "apply_updates", "Applying updates...")

        # --- Step 2+3: Request and Apply (with validation retry) ---
        log.info(f"{_INPUT}Query for '{branch_name}' suggests changes. Requesting field updates list...{_RESET}")

        return self._generate_branch_updates_with_retry(
            branch_name, data, formatted_data, update_template, schema_class, keys, phase_id, pm,
        )

    def _branch_update_only(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        update_template: str,
        schema_class: ParsedSchemaClass,
        keys: list,
        phase_id: str,
        pm,
    ) -> bool:
        """Update-only branch pass (config['skip_query']): run the self-detecting
        branch update template directly, without the pre-query pre-filter."""
        log.info(f"{_GRAY}Update-only: checking '{branch_name}' for updates.{_RESET}")
        pm.start_step(phase_id, "apply_updates", "Applying updates...")
        return self._generate_branch_updates_with_retry(
            branch_name, data, formatted_data, update_template, schema_class, keys, phase_id, pm
        )

    def _path_terminal_default(self, keyList: list, schema_class) -> Any:
        """Determine the default container for the terminal node of a parent path.

        Walks the parent path through the schema, resolving through
        dict[str, Dataclass] layers to reach the correct class level, then
        checks the terminal field's type. Returns [] for list fields, {} otherwise.
        """
        if schema_class is None:
            return {}
        try:
            # A path can end on a map key rather than a field name (`relationships.<name>`
            # addresses a list declared as the map's value type). Resolve the declared
            # type of the parent path first so an append into a missing list slot
            # materialises a list, not a dict keyed by '-' (s165).
            declared = self._declared_type_at(keyList[:-1], schema_class)
            if getattr(declared, "__origin__", None) is list and (
                str(keyList[-1]) == "-" or str(keyList[-1]).lstrip("-").isdigit()
            ):
                return []
            if getattr(declared, "__origin__", None) is dict:
                return {}
            cls = schema_class
            while cls.definition_type == "alias":
                inner = cls._field.type if cls._field else None
                if isinstance(inner, ParsedSchemaClass):
                    cls = inner
                else:
                    return {}

            parent_keys = keyList[:-1]
            # Walk all parent keys except the terminal to resolve through
            # dict[str, Dataclass] / list[Dataclass] layers
            for key in parent_keys[:-1]:
                if not isinstance(key, str) or not cls._fields or key not in cls._fields:
                    break
                ftype = cls._fields[key].type
                origin = getattr(ftype, '__origin__', None)
                if origin not in (dict, list):
                    break
                args = getattr(ftype, '__args__', ())
                val_type = args[-1] if args else None
                if not isinstance(val_type, ParsedSchemaClass):
                    break
                # Resolve through alias wrappers
                v = val_type
                while v.definition_type == "alias":
                    inner = v._field.type if v._field else None
                    if not isinstance(inner, ParsedSchemaClass):
                        v = None
                        break
                    v = inner
                if v is None:
                    break
                cls = v

            # Check the terminal field's type
            terminal = parent_keys[-1] if parent_keys else None
            if isinstance(terminal, str) and cls._fields and terminal in cls._fields:
                ftype = cls._fields[terminal].type
                if getattr(ftype, '__origin__', None) is list:
                    return []

            return {}
        except Exception:
            return {}

    def _get_valid_schema_fields(self, schema_class) -> set[str]:
        """Extract valid field names from a ParsedSchemaClass.

        Resolves through alias types to the aliased dataclass. Returns an empty
        set if no fields can be determined.
        """
        try:
            cls = schema_class
            # Resolve through alias wrappers (e.g. StoryEvents -> StoryEvent)
            while cls is not None and cls.definition_type == "alias":
                inner = cls._field.type if cls._field else None
                if isinstance(inner, type(cls)):
                    cls = inner
                else:
                    return set()  # alias to a non-class type; no fields to check
            if cls is not None and cls.definition_type == "dataclass" and cls._fields:
                return set(cls._fields.keys())
        except Exception:
            pass
        return set()

    def _coerce_value_to_schema_type(self, value: Any, schema_class, keyList: list) -> Any:
        """Coerce a value to match the schema-declared container type.

        The LLM sometimes emits an empty list where the schema expects a dict
        (or vice versa). This walks the schema to resolve the terminal field's
        declared type and coerces empty containers to the correct type.
        Non-empty mismatches are logged but left as-is (cannot safely convert).
        """
        if schema_class is None or len(keyList) < 2:
            return value
        try:
            cls = schema_class
            while cls.definition_type == "alias":
                inner = cls._field.type if cls._field else None
                if isinstance(inner, ParsedSchemaClass):
                    cls = inner
                else:
                    return value

            # Walk through parent keys to reach the containing dataclass
            for key in keyList[:-1]:
                if not isinstance(key, str) or not cls._fields or key not in cls._fields:
                    return value
                ftype = cls._fields[key].type
                origin = getattr(ftype, '__origin__', None)
                if origin not in (dict, list):
                    return value
                args = getattr(ftype, '__args__', ())
                val_type = args[-1] if args else None
                if not isinstance(val_type, ParsedSchemaClass):
                    return value
                v = val_type
                while v.definition_type == "alias":
                    inner = v._field.type if v._field else None
                    if not isinstance(inner, ParsedSchemaClass):
                        v = None
                        break
                    v = inner
                if v is None:
                    return value
                cls = v

            # Check the terminal field's declared type
            terminal = keyList[-1]
            if not isinstance(terminal, str) or not cls._fields or terminal not in cls._fields:
                return value
            ftype = cls._fields[terminal].type
            origin = getattr(ftype, '__origin__', None)
            if origin is dict and isinstance(value, list) and len(value) == 0:
                return {}
            if origin is list and isinstance(value, dict) and len(value) == 0:
                return []
        except Exception:
            pass
        return value

    @staticmethod
    def _resolve_alias_type(ftype):
        """Follow alias definitions to the underlying type (KnowledgeMap -> dict[str, KnowledgeItem])."""
        depth = 0
        while getattr(ftype, "definition_type", None) == "alias" and depth < 8:
            ftype = getattr(getattr(ftype, "_field", None), "type", None)
            if ftype is None:
                return None
            depth += 1
        return ftype

    def _resolve_path_kind(self, keyList: list, schema_class) -> tuple[str | None, Any]:
        """Classify `keyList` against the schema.

        Returns ("entry", entry_type) when the path names one entry inside a declared
        container field, ("container", value_type) when it names the container itself,
        ("field", None) for a declared field, and (None, None) when it resolves to
        neither. Alias fields resolve to their underlying container (a subject-level
        `entries` map declared as `dict[str, KnowledgeItem]` is a container like any
        other).
        """
        if schema_class is None or not keyList:
            return None, None
        node = self._resolve_alias_type(schema_class)
        n = len(keyList)
        i = 0
        while i < n:
            fields = getattr(node, "_fields", None)
            key = keyList[i]
            if not isinstance(fields, dict) or not isinstance(key, str) or key not in fields:
                return None, None
            ftype = self._resolve_alias_type(fields[key].type)
            origin = getattr(ftype, "__origin__", None)
            args = getattr(ftype, "__args__", None) or ()
            if origin in (dict, list):
                value_type = self._resolve_alias_type(args[-1] if args else None)
                if i == n - 1:
                    return "container", value_type
                if i == n - 2:
                    return "entry", value_type
                if getattr(value_type, "_fields", None) is None:
                    return "field", None
                node = value_type
                i += 2
                continue
            if i == n - 1:
                return "field", None
            if getattr(ftype, "_fields", None) is None:
                return None, None
            node = ftype
            i += 1
        return None, None

    def _declared_type_at(self, keyList: list, schema_class):
        """The schema-declared type of the value a path addresses, or None when unresolvable.

        Walks `keyList` from the entry class through field names, map keys and list
        indices, resolving alias wrappers, and returns the type of the last step:
        `['events']` on an Element gives `dict[str, str]`, `['relationships', '<name>']`
        on a Character gives `list[CharacterRelationship]`. The origin of the result
        says which container a terminal key writes into (dict = a map, list = a list,
        no origin = an object of named fields or a scalar).
        """
        if schema_class is None or not keyList:
            return None
        node = self._resolve_alias_type(schema_class)
        for key in keyList:
            if node is None:
                return None
            origin = getattr(node, "__origin__", None)
            if origin in (dict, list):
                args = getattr(node, "__args__", None) or ()
                node = self._resolve_alias_type(args[-1] if args else None)
                continue
            fields = getattr(node, "_fields", None)
            if isinstance(fields, dict) and isinstance(key, str) and key in fields:
                node = self._resolve_alias_type(fields[key].type)
                continue
            return None
        return node

    def _path_targets_entry(self, keyList: list, schema_class) -> bool:
        """True when `keyList` addresses a whole dataclass entry, not a field inside one.

        `goals.pass_the_ashen_gate` is such a path: its parent is a dict whose value type is a
        ParsedSchemaClass, and the final key names that entry. `goals.a.hiding` addresses a
        field of an entry and is free to be null -- the not-applicable convention is legal for
        fields. Writing null to an entry instead produces a slot both write paths refuse, so no
        later update can revive it.
        """
        kind, value_type = self._resolve_path_kind(keyList, schema_class)
        if kind == "entry":
            return True
        return kind == "container" and getattr(value_type, "_fields", None) is not None

    def _is_relationship_container(self, keyList: list, schema_class) -> bool:
        """True when `keyList` addresses a whole relationship container field.

        `knows` and `relationships` hold referents to other entries, and every
        referent is a key the model has to reproduce from memory. A container-level
        write therefore re-emits the whole map -- measurably the source of the
        fabricated referents and of the empty wipes (`knows == {}`) that dropped
        real edges in s151/s153. Per-key writes (`knows.<slug>`) stay legal: they
        can only add, restate, or remove one named entry.
        """
        if schema_class is None or len(keyList) != 1:
            return False
        field_name = keyList[0]
        if not isinstance(field_name, str) or field_name.startswith("_"):
            return False
        try:
            declared = schema_class.get_relationship_fields() or {}
        except Exception:
            return False
        if field_name not in declared:
            return False
        kind, _ = self._resolve_path_kind(keyList, schema_class)
        return kind == "container"

    def _is_entry_removal(self, keyList: list, schema_class) -> bool:
        """True when `keyList` names one entry inside a declared container field.

        A key of a dict-of-structs (goals.<slug>, current_state.conditions.<slug>,
        knows.<slug>), a key of a dict of scalars (held_by.<name>) or an index into
        a list field. Never a struct field, never the container itself, never a
        private `_`-prefixed key.
        """
        if schema_class is None or len(keyList) < 2:
            return False
        if any(isinstance(k, str) and k.startswith("_") for k in keyList):
            return False
        kind, _ = self._resolve_path_kind(keyList, schema_class)
        return kind == "entry"

    def _is_top_level_entry_removal(self, keyList: list, schema_class) -> bool:
        """True when `keyList` deletes an entry of the subject's own entry store.

        `entries.<slug>` on a subject-root branch (or `scenes.<name>` from the Events
        root) names a top-level entry, not a record inside one entry. Entries persist:
        a superseded fact stays and retrieval decides what renders. The removal is
        ignored without an error, so the retry loop is not engaged.
        """
        if schema_class is None or len(keyList) != 2:
            return False
        kind, value_type = self._resolve_path_kind(keyList, schema_class)
        if kind != "entry" or getattr(value_type, "_fields", None) is None:
            return False
        root_name = getattr(schema_class, "name", None)
        return any(getattr(d, "struct", None) == root_name for d in SUBJECTS.all())

    def _validate_relationship_referent(self, keyList: list, schema_class) -> tuple[str | None, str | None]:
        """Layer 4c: a relationship key must name a live entry of the declared target subject.

        The model reproduces referent slugs from memory and paraphrases them instead of
        copying (s153: 5 of 5 fabricated slugs were token-overlap near-misses of real keys;
        s158: 34 of 44 stored `knows` targets absent from `knowledge.json`). An unresolvable
        key is rejected with the nearest live keys so the retry can pick the right one. A key
        that names exactly one live entry under the engine's identity rule (case, leading
        articles, punctuation) is canonicalized onto that entry instead of rejected: the
        model cannot reproduce apostrophes, and the written key is rewritten in place so the
        update addresses the live entry rather than minting a dangling twin.

        Returns (error message, canonical key) — the canonical key is returned only when the
        written referent was rewritten (`keyList[1]` already carries it).
        """
        if schema_class is None or len(keyList) < 2:
            return None, None
        field_name = keyList[0]
        if not isinstance(field_name, str) or field_name.startswith("_"):
            return None, None
        spec = dynamic_option_fields(schema_class).get(field_name)
        if not spec:
            return None, None
        referent = keyList[1]
        if not isinstance(referent, str) or referent.startswith("_"):
            return None, None
        subject_keys = referent_subject_keys(spec)
        targets = referent_targets(spec)
        if not targets:
            return None, None
        live = live_referent_keys(self.all_subjects_data, self._turn_new_entries, targets)
        if not live:
            return None, None
        canonical, hits = resolve_live_referent(referent, live)
        if canonical == referent:
            return None, None
        if canonical is not None:
            keyList[1] = canonical
            return None, canonical
        where = "/".join(subject_keys)
        if hits:
            return (
                f"path '{field_name}.{referent}': '{referent}' matches several live {where} entries "
                f"({', '.join(sorted(hits))}); copy one of them exactly"
            ), None
        owners = self._referent_other_owners(targets, referent)
        if owners:
            other = " or ".join(owners)
            return (
                f"path '{field_name}.{referent}': '{referent}' is a {other} entry, not a {where} entry"
                f" (this field only accepts {where} keys)"
            ), None
        nearest = nearest_referents(referent, live)
        hint = f"; nearest keys: {', '.join(nearest)}" if nearest else ""
        return (
            f"path '{field_name}.{referent}': '{referent}' is not a live {where} entry"
            f"{hint} (keys must be copied exactly from the existing entries)"
        ), None

    @staticmethod
    def _canonical_path_str(path_str: str, field_name: str, written: str | None, canonical: str) -> str:
        """Rewrite the referent segment of a display path to the canonical key."""
        if not isinstance(written, str) or not isinstance(canonical, str) or not path_str:
            return path_str
        head, sep, tail = path_str.rpartition(f"{field_name}.")
        if not sep:
            return path_str
        if tail == written or tail.startswith(written + "."):
            return head + sep + canonical + tail[len(written):]
        return path_str

    def _referent_other_owners(self, targets, referent: str) -> list[str]:
        """Entity types of the subjects outside `targets` that hold an entry named `referent`."""
        allowed = {(t[0] if isinstance(t, tuple) else t) for t in (targets or [])}
        wanted = _normalize_entry_name(referent)
        if not wanted:
            return []
        exact: list[str] = []
        near: list[str] = []
        for desc in SUBJECTS.all():
            buckets = SUBJECTS.bucket_entity_types(desc.key)
            candidates = (
                [(desc.key, bucket, etype) for bucket, etype in buckets.items()]
                if buckets else [(desc.key, None, desc.entity_type)]
            )
            if desc.key in allowed and not buckets:
                continue
            for key, bucket, etype in candidates:
                if key in allowed:
                    continue
                live = live_referent_keys(self.all_subjects_data, self._turn_new_entries, [(key, bucket)])
                if referent in live:
                    exact.append(etype)
                elif any(_normalize_entry_name(k) == wanted for k in live):
                    near.append(etype)
        return sorted(set(exact or near))

    @staticmethod
    def _remove_entry(data: dict, keyList: list) -> tuple[bool, Any]:
        """Delete the entry named by `keyList`. Returns (removed, old_value)."""
        if not keyList:
            return False, None
        parent = recursive_get(data, keyList[:-1]) if len(keyList) > 1 else data
        last = keyList[-1]
        if isinstance(parent, dict):
            if last not in parent:
                return False, None
            return True, parent.pop(last)
        if isinstance(parent, list):
            try:
                idx = int(last)
            except (TypeError, ValueError):
                return False, None
            if not (-len(parent) <= idx < len(parent)):
                return False, None
            return True, parent.pop(idx)
        return False, None

    @staticmethod
    def _alias_write_owner(keyList: list, branch_name: str, alias_field: str) -> str | None:
        """Name of the entry whose alias list this path writes, or None."""
        if not keyList or alias_field not in keyList:
            return None
        idx = keyList.index(alias_field)
        tail = keyList[idx + 1:]
        if any(not (isinstance(k, int) or (isinstance(k, str) and k.lstrip("-").isdigit())) for k in tail):
            return None
        if idx == 0:
            return branch_name.rsplit(".", 1)[-1] if branch_name else None
        owner = keyList[idx - 1]
        return owner if isinstance(owner, str) else None

    @staticmethod
    def _writes_self_alias(value, owner: str) -> bool:
        """True when the value stores the owning entry's own name as an alias."""
        want = _normalize_entry_name(owner)
        values = value if isinstance(value, list) else [value]
        return any(isinstance(v, str) and _normalize_entry_name(v) == want for v in values)

    def _validate_branch_updates(
        self,
        branch_name: str,
        data: dict,
        llm_response_text: str,
        schema_class=None,
    ) -> tuple[list[dict], list[str]]:
        """Parse and validate LLM branch-update paths without applying them.

        Returns (valid_updates, error_messages) where each valid update is
        {"path": str, "value": Any, "keyList": list} and each error message
        is a human-readable string suitable for retry feedback.
        """
        parsed_updates = self._parse_llm_field_updates(llm_response_text, branch_name)
        if not parsed_updates:
            # Distinguish "LLM said no updates needed" from "response was unparseable"
            if _is_negative_verdict(llm_response_text):
                return [], []
            return [], ["response contained no parseable updates"]

        valid_updates = []
        errors = []
        removals = 0
        alias_field = self._get_effective_setting(data, schema_class, "alias_field") or "aliases" if schema_class else "aliases"

        # RFC 6902 semantics: each op in a patch applies to the state the earlier ops
        # left behind, so an op may index a list that a previous op in the same batch
        # just grew. Validate against a scratch copy; `data` is only touched by the
        # apply pass. Copy-on-write: a single-op batch never copies.
        _sim = data

        def _sim_apply(update: dict) -> None:
            nonlocal _sim
            if _sim is data:
                _sim = copy.deepcopy(data)
            _keys = update["keyList"]
            if update.get("remove"):
                self._remove_entry(_sim, _keys)
                return
            if update.get("op") == "add" and len(_keys) > 1:
                _p = recursive_get(_sim, _keys[:-1])
                _tk = _keys[-1]
                if isinstance(_p, list) and isinstance(_tk, str) and _tk.isdigit() and 0 <= int(_tk) < len(_p):
                    _p.insert(int(_tk), update["value"])
                    return
            recursive_set(_sim, _keys, update["value"])
        for update_item in parsed_updates:
            path_str = update_item["path"]
            value = update_item["value"]
            pointer_keys = update_item.get("keys")

            # Layer 1: strip branch-name prefix
            if "." in branch_name and path_str.startswith(branch_name + "."):
                path_str = path_str[len(branch_name) + 1:]
            if pointer_keys and pointer_keys[0] == branch_name:
                pointer_keys = pointer_keys[1:]
                path_str = ".".join(pointer_keys)

            keyList = list(pointer_keys) if pointer_keys else split_keys_to_list(path_str)
            keyList = _resolve_path_keys(_sim, keyList)
            op = update_item.get("op")
            move_from = None
            from_path = None

            # RFC 6902 move/copy: the source value is read here, the source entry is
            # removed at apply time (move only). A move deletes from the state, so the
            # source obeys the same removal rules as an explicit removal.
            if op in ("move", "copy"):
                from_keys = update_item.get("from_keys") or split_keys_to_list(update_item.get("from") or "")
                from_keys = _resolve_path_keys(_sim, list(from_keys))
                from_path = update_item.get("from") or ".".join(str(k) for k in from_keys)
                _absent = object()
                source = recursive_get(_sim, from_keys, _absent) if from_keys else _absent
                if not from_keys or source is _absent:
                    errors.append(f"path '{path_str}': {op} source '{from_path}' does not exist")
                    continue
                if any(isinstance(k, str) and k.startswith("_") for k in from_keys):
                    errors.append(f"path '{path_str}': cannot {op} a private field ('{from_path}')")
                    continue
                if op == "move":
                    if len(from_keys) < len(keyList) and keyList[:len(from_keys)] == from_keys:
                        errors.append(f"path '{path_str}': cannot move '{from_path}' into itself")
                        continue
                    if self._is_top_level_entry_removal(from_keys, schema_class):
                        errors.append(f"path '{path_str}': cannot move a top-level entry ('{from_path}')")
                        continue
                    if not self._is_entry_removal(from_keys, schema_class):
                        errors.append(
                            f"path '{path_str}': only an entry inside a container can be moved ('{from_path}')"
                        )
                        continue
                    move_from = from_keys
                value = copy.deepcopy(source)

            # Layer 2: parent existence — create missing intermediates with
            # schema-appropriate container types. recursive_get returns None the
            # moment any intermediate is a scalar, so an existence check alone
            # cannot distinguish "missing" from "blocked by a scalar" -- walk the
            # ancestor chain explicitly and report blocking scalars as errors.
            if len(keyList) > 1:
                _ancestor = _sim
                _blocked_at = None
                _bad_index = None
                for _pos, _k in enumerate(keyList[:-1]):
                    if isinstance(_ancestor, dict):
                        if _k not in _ancestor:
                            break
                        _ancestor = _ancestor[_k]
                    elif isinstance(_ancestor, list):
                        # indexable: only descend when the path gives an index
                        if not isinstance(_k, str) or not _k.lstrip('-').isdigit():
                            _blocked_at = _k
                            break
                        if _k.startswith('-'):
                            _bad_index = (_k, len(_ancestor), '.'.join(str(k) for k in keyList[:_pos]), True, False)
                            break
                        _idx = int(_k)
                        if _idx >= len(_ancestor):
                            # Writing a field below a missing index would materialise a blank entry
                            # (no name), so only an existing index may be written through.
                            _missing = _idx == len(_ancestor)
                            _bad_index = (_k, len(_ancestor), '.'.join(str(k) for k in keyList[:_pos]), False, _missing)
                            break
                        _ancestor = _ancestor[_idx]
                    elif _ancestor is None or isinstance(_ancestor, (str, int, float, bool)):
                        _blocked_at = _k
                        break
                    else:
                        break
                if _blocked_at is not None:
                    if _blocked_at == '-':
                        errors.append(f"path '{path_str}': '-' appends to a list and must be the final key")
                        continue
                    _traversed = '.'.join(str(k) for k in keyList[:keyList.index(_blocked_at)])
                    errors.append(f"path '{path_str}': cannot traverse into scalar at '{_traversed}'")
                    continue
                if _bad_index is not None:
                    _idx, _n, _prefix, _negative, _missing = _bad_index
                    _range = f"0-{_n - 1}" if _n else "none"
                    if _negative:
                        _what = f"negative index {_idx} is not supported"
                        _hint = f"use {_n} to append one or replace the whole list"
                    elif _missing:
                        _what = f"index {_idx} does not name an existing entry"
                        _hint = f"write the whole entry at index {_n} or replace the whole list"
                    else:
                        _what = f"index {_idx} is out of range"
                        _hint = f"use {_n} to append one or replace the whole list"
                    errors.append(
                        f"path '{path_str}': {_what} — '{_prefix}' has {_n} "
                        f"entrie(s) (valid indices {_range}; {_hint})"
                    )
                    continue
                if str(keyList[-1]).strip() == '-' and schema_class is not None:
                    # '-' is an append position, which only a list has. A map key or an
                    # object field cannot be appended: recursive_set would store '-' as a
                    # literal key, and the referent layer then reports a fabricated entry.
                    _declared = self._declared_type_at(keyList[:-1], schema_class)
                    _corigin = getattr(_declared, "__origin__", None)
                    if _declared is not None and _corigin is not list:
                        _prefix = '.'.join(str(k) for k in keyList[:-1])
                        if _corigin is dict:
                            _shape = "a map keyed by name"
                            if dynamic_option_fields(schema_class).get(_prefix):
                                _hint = f"write '{_prefix}.<existing key>' (the keys are listed under REFERENT KEYS)"
                            else:
                                _hint = f"write '{_prefix}.<name>'"
                        else:
                            _shape = "an object of named fields"
                            _hint = f"write '{_prefix}.<field>'"
                        errors.append(
                            f"path '{path_str}': '-' appends to a list, but '{_prefix}' is {_shape} ({_hint})"
                        )
                        continue
                _parent = recursive_get(_sim, keyList[:-1])
                if isinstance(_parent, list):
                    # The walk above stops at keyList[:-1]; the terminal key itself
                    # can name a list index, which recursive_set would pad with None.
                    _tkey = str(keyList[-1]).strip()
                    _prefix = '.'.join(str(k) for k in keyList[:-1])
                    _n = len(_parent)
                    _range = f"0-{_n - 1}" if _n else "none"
                    if _tkey == '-':
                        if op == 'remove':
                            errors.append(
                                f"path '{path_str}': '-' appends and cannot be removed — '{_prefix}' has {_n} entrie(s)"
                            )
                            continue
                    elif _tkey.startswith('-'):
                        errors.append(f"path '{path_str}': negative index {_tkey} is not supported — '{_prefix}' has {_n} entrie(s)")
                        continue
                    elif _tkey.isdigit() and int(_tkey) > _n:
                        if op == 'remove':
                            errors.append(
                                f"path '{path_str}': index {int(_tkey)} is out of range — '{_prefix}' has {_n} "
                                f"entrie(s) (valid indices {_range}; use {_n} to append one or replace the whole list)"
                            )
                            continue
                        # Writing a whole entry past the end of a list: clamp to an append
                        # rather than spending a retry on the arithmetic.
                        log.info(
                            f"{_GRAY}[{branch_name}] Clamping out-of-range index {_tkey} to append at {_n}: "
                            f"{path_str}{_RESET}"
                        )
                        keyList[-1] = str(_n)
                    if _tkey != '-' and not _tkey.isdigit():
                        errors.append(
                            f"path '{path_str}': '{_tkey}' is not a list index — '{_prefix}' has {_n} "
                            f"entrie(s) (valid indices {_range}; use {_n} to append one or replace the whole list)"
                        )
                        continue
                if _parent is None:
                    _term = self._path_terminal_default(keyList, schema_class)
                    recursive_set(_sim, keyList[:-1], _term)
                    if _sim is not data:
                        recursive_set(data, keyList[:-1], _term)
                elif isinstance(_parent, (str, int, float, bool)):
                    _traversed = '.'.join(str(k) for k in keyList[:-1])
                    errors.append(f"path '{path_str}': cannot traverse into scalar at '{_traversed}'")
                    continue

            # Layer 3: schema conformity
            if schema_class is not None and len(keyList) > 1:
                _valid_fields = self._get_valid_schema_fields(schema_class)
                if _valid_fields:
                    _first = keyList[0]
                    if isinstance(_first, str) and not _first.startswith('_') and _first not in _valid_fields:
                        _field_key = keyList[1]
                        if isinstance(_field_key, str) and not _field_key.startswith('_') and _field_key not in _valid_fields:
                            errors.append(f"path '{path_str}': '{_field_key}' is not a valid field")
                            continue

            # Layer 4: coerce empty container type mismatch (LLM emits [] where dict expected)
            value = self._coerce_value_to_schema_type(value, schema_class, keyList)

            # Alias guard: an alias equal to the entry's own name resolves to nothing,
            # and writing it replaces the alias the reidentify pass just recorded.
            _owner = self._alias_write_owner(keyList, branch_name, alias_field)
            if _owner is not None and self._writes_self_alias(value, _owner):
                log.info(f"{_GRAY}[{branch_name}] Ignoring self-alias write: {path_str}{_RESET}")
                continue

            # Layer 4b: a relationship container is written one referent at a time.
            # Re-emitting the whole map forces the model to reproduce every key from
            # memory, which is where the fabricated referents and the empty wipes
            # (`knows == {}`) came from. Per-key writes are unaffected.
            if self._is_relationship_container(keyList, schema_class):
                errors.append(
                    f"path '{path_str}': write relationship entries one at a time "
                    f"('{keyList[0]}.<key>'); replacing the whole set is not allowed"
                )
                continue

            # Layer 5: a null (or a remove op) on a whole dataclass entry deletes that
            # entry. Null on a field stays legal (Goal.hiding is legitimately null for
            # "not applicable"); a removal only ever addresses an entry inside a
            # declared container, never a struct field and never the container itself.
            if update_item.get("op") == "remove" or (value is None and self._path_targets_entry(keyList, schema_class)):
                if self._is_top_level_entry_removal(keyList, schema_class):
                    log.info(f"{_GRAY}[{branch_name}] Ignoring removal of a top-level entry: {path_str}{_RESET}")
                    continue
                if not self._is_entry_removal(keyList, schema_class):
                    errors.append(
                        f"path '{path_str}': only an entry inside a container can be removed"
                    )
                    continue
                if removals >= self._MAX_ENTRY_REMOVALS:
                    errors.append(
                        f"path '{path_str}': too many removals in one update (max {self._MAX_ENTRY_REMOVALS})"
                    )
                    continue
                removals += 1
                _upd = {"path": path_str, "value": None, "keyList": keyList, "remove": True}
                valid_updates.append(_upd)
                _sim_apply(_upd)
                continue

            # Layer 4c: a relationship key must name a live entry of the declared target
            # subject (plus this turn's mints). Removals were handled in Layer 5 and are
            # free to name a dangling key -- cleaning one up is the point. A punctuation-only
            # variant of one live key is canonicalized onto it (the model cannot reproduce
            # apostrophes); the rewrite lands on keyList, so the update targets the live key.
            _written_referent = keyList[1] if len(keyList) > 1 else None
            referent_error, canonical_referent = self._validate_relationship_referent(keyList, schema_class)
            if referent_error:
                errors.append(referent_error)
                continue
            if canonical_referent is not None:
                log.info(
                    f"{_GRAY}[{branch_name}] Canonicalizing relationship key: {path_str} -> "
                    f"'{canonical_referent}'{_RESET}"
                )
                path_str = self._canonical_path_str(path_str, keyList[0], _written_referent, canonical_referent)

            # A struct entry must be written as an object — a scalar would replace
            # the whole entry instead of updating a field inside it.
            entry_kind, entry_type = self._resolve_path_kind(keyList, schema_class)
            if (
                entry_kind == "entry"
                and getattr(entry_type, "_fields", None) is not None
                and not isinstance(value, dict)
            ):
                errors.append(
                    f"path '{path_str}': expected an object for this entry, got {type(value).__name__}"
                )
                continue

            if move_from is not None:
                if removals >= self._MAX_ENTRY_REMOVALS:
                    errors.append(
                        f"path '{path_str}': too many removals in one update (max {self._MAX_ENTRY_REMOVALS})"
                    )
                    continue
                removals += 1
                _upd = {"path": from_path, "value": None, "keyList": move_from, "remove": True}
                valid_updates.append(_upd)
                _sim_apply(_upd)

            _upd = {"path": path_str, "value": value, "keyList": keyList, "op": op}
            valid_updates.append(_upd)
            _sim_apply(_upd)

        return valid_updates, errors

    def _apply_validated_updates(
        self,
        branch_name: str,
        data: dict,
        valid_updates: list[dict],
        phase_id: str,
        pm,
        schema_class=None,
    ) -> bool:
        """Apply pre-validated branch updates (recursive_set + null hygiene)."""
        formatted_updates = []
        for update in valid_updates:
            path_str = update["path"]
            value = update["value"]
            keyList = update["keyList"]
            if update.get("remove"):
                try:
                    removed, old_value = self._remove_entry(data, keyList)
                    if removed:
                        log.info(f"{_GRAY}[{branch_name}] Removing entry: {path_str} (was {json.dumps(old_value, default=str)[:200]}){_RESET}")
                        formatted_updates.append({"path": path_str, "value": None, "old_value": old_value, "removed": True})
                    else:
                        log.info(f"{_GRAY}[{branch_name}] Removal target absent: {path_str}{_RESET}")
                except Exception as e:
                    log.error(f"{_ERROR}[{branch_name}] Failed to remove {path_str}: {e}{_RESET}")
                continue
            # RFC 6902 add on an array index inserts (shifting later elements); the native
            # path/value form and replace both overwrite. Index == len and '-' append.
            if update.get("op") == "add" and len(keyList) > 1:
                _parent = recursive_get(data, keyList[:-1])
                _tkey = keyList[-1]
                if isinstance(_parent, list) and isinstance(_tkey, str) and _tkey.isdigit():
                    _idx = int(_tkey)
                    if 0 <= _idx < len(_parent):
                        value = strip_underscore_keys(value)
                        log.info(f"{_GRAY}[{branch_name}] Inserting entry at {path_str} == {json.dumps(value, indent=None)}{_RESET}")
                        _parent.insert(_idx, value)
                        formatted_updates.append({"path": path_str, "value": value, "old_value": None, "inserted": True})
                        continue
            # H3 (referent-resolution gate): retarget dangling referents in the
            # value onto their canonical same-branch node.
            value = _retarget_value(value, data)
            if isinstance(value, dict) and schema_class is not None:
                # A whole-entry write (`entries.<name>` = {...}) carries its
                # relationship maps past Layer 4c, which only sees paths ending at a
                # relationship key. Drop the keys that name no live entry.
                _entry_cls = self._declared_type_at(keyList, schema_class)
                if _entry_cls is not None and getattr(_entry_cls, "_fields", None) is not None:
                    prune_unresolvable_referents(
                        _entry_cls, value, self.all_subjects_data, self._turn_new_entries,
                        log_fn=lambda m: log.info(f"{_GRAY}[{branch_name}] Referent prune: {m}{_RESET}"),
                    )
            try:
                old_value = recursive_get(data, keyList)
                value = merge_underscore_preserve(value, old_value)
                log.info(f"{_GRAY}[{branch_name}] Applying update: {path_str} == {json.dumps(old_value, indent=None)}{_RESET}")
                recursive_set(data, keyList, value)
                # self._record_history(data, path_str, old_value, value)
                # Null hygiene
                stored = recursive_get(data, keyList)
                if isinstance(stored, list):
                    cleaned_list = [
                        v for v in stored
                        if v is not None and v != "" and str(v).strip().lower() not in ("null", "none")
                    ]
                    if len(cleaned_list) != len(stored):
                        recursive_set(data, keyList, cleaned_list)
                formatted_updates.append({"path": path_str, "value": value, "old_value": old_value})
            except Exception as e:
                log.error(f"{_ERROR}[{branch_name}] Failed to apply update {path_str} = {repr(value)}: {e}{_RESET}")
        if formatted_updates:
            pm.done_step(phase_id, "apply_updates", f"Applied {len(formatted_updates)} update(s)", {"updates": formatted_updates})
        else:
            pm.done_step(phase_id, "apply_updates", "No updates to apply")
        return True

    def _generate_branch_updates_with_retry(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        update_template: str,
        schema_class: ParsedSchemaClass,
        keys: list,
        phase_id: str,
        pm,
        state: dict | None = None,
        max_retries: int = 2,
    ) -> bool:
        """Generate branch updates from the LLM with validation retry.

        Builds the prompt, calls the LLM, validates the parsed paths, and
        retries (up to max_retries) with error feedback if validation fails.
        Applies whatever valid updates remain after the final attempt.
        """
        current_custom_state = state if state is not None else (self.custom_state or {})

        base_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",
            formatted_data=formatted_data,
            prompt_template_str=update_template,
            target_schema_or_type=schema_class,
            keys=keys,
        )
        if not base_prompt:
            return True

        full_prompt = base_prompt + self._prompts._context_restatement(formatted_data, branch_name, keys)
        stopping_strings = ["NO", "END"]

        llm_response_text = ""
        valid_updates: list[dict] = []
        errors: list[str] = []
        merged_updates: dict[tuple, dict] = {}

        for attempt in range(max_retries + 1):
            if attempt > 0:
                # Append validation feedback from the previous attempt
                feedback = "\n\nYour previous response had the following problems:\n"
                for err in errors:
                    feedback += f"- {err}\n"
                feedback += (
                    "\nRespond again with the complete list of updates for this branch: repeat the valid "
                    "updates unchanged, fix or drop only the rejected paths, and omit nothing that was "
                    "accepted. Use NO_UPDATES_REQUIRED if there are no valid updates."
                )
                effective_prompt = full_prompt + feedback
                pm.warn_step(phase_id, "apply_updates", f"Retry {attempt}/{max_retries}: {len(errors)} validation error(s)")
            else:
                effective_prompt = full_prompt
                pm.update_step(phase_id, "apply_updates", "Requesting field updates...")

            llm_response_text, _ = self.summarizer.generate_with_sse(
                prompt=effective_prompt,
                state=current_custom_state,
                phase_id=phase_id,
                step_id="apply_updates",
                history_path=self.history_path,
                stopping_strings=stopping_strings,
                match_prefix_only=True,
            )

            try:
                check_stop()
            except StopRequested:
                return True

            # Validate
            valid_updates, errors = self._validate_branch_updates(
                branch_name, data, llm_response_text, schema_class
            )

            # A retry returns a fresh list and tends to drop the paths that already passed;
            # union the valid ones by canonical path key so a later attempt only overrides
            # the keys it actually re-sends.
            for update in valid_updates:
                merged_updates[tuple(str(k) for k in update.get("keyList") or ())] = update

            if not errors:
                break  # All paths valid, no retry needed

            log.warning(f"{_WARNING}[{branch_name}] {len(errors)} path(s) failed validation (attempt {attempt + 1}/{max_retries + 1}):{_RESET}")
            for err in errors:
                log.warning(f"{_WARNING}  {err}{_RESET}")

        # Apply whatever valid updates we have (fail-safe: partial is better than none)
        if merged_updates:
            return self._apply_validated_updates(branch_name, data, list(merged_updates.values()), phase_id, pm, schema_class)
        else:
            pm.done_step(phase_id, "apply_updates", "No valid updates after all attempts")
            log.info(f"{_GRAY}No valid updates to apply for '{branch_name}'.{_RESET}")
            return True

    def _generate_validated_entry(
        self,
        prompt: str,
        schema_class: ParsedSchemaClass | None,
        phase_id: str,
        step_id: str,
        max_retries: int = 2,
    ) -> tuple[dict | None, str | None]:
        """LLM call → JSON parse → schema validation → retry with feedback.

        Returns (entry, last_error). entry is the validated dict, or None if
        all attempts failed. last_error is the final error message (None on success).
        """
        pm = self._phase_manager
        current_custom_state = self.custom_state or {}
        last_error = None

        for attempt in range(max_retries + 1):
            effective_prompt = prompt
            if attempt > 0 and last_error:
                effective_prompt = prompt + (
                    f"\n\nYour previous attempt was rejected: {last_error}\n"
                    f"Respond with ONLY the corrected JSON object."
                )
                pm.warn_step(phase_id, step_id, f"Retry {attempt}/{max_retries}: {last_error}")
            else:
                pm.update_step(phase_id, step_id, "Generating entry...")

            llm_response, _ = self.summarizer.generate_using_tgwui(
                prompt=effective_prompt,
                state=current_custom_state,
                history_path=self.history_path,
                phase_id=phase_id,
                step_id=step_id,
            )

            try:
                check_stop()
            except StopRequested:
                return None, "stopped"

            stripped = strip_response(llm_response)

            try:
                parsed = _tolerant_json_loads(stripped)
            except json.JSONDecodeError:
                snippet = stripped[:120].replace("\n", " ")
                last_error = f"response was not valid JSON (started with: {snippet}...)"
                continue

            if not isinstance(parsed, dict):
                last_error = f"response parsed to {type(parsed).__name__}, not a JSON object"
                continue

            if not parsed:
                last_error = "response was empty after parsing"
                continue

            if _is_schema_echo(parsed):
                last_error = "response reproduced the schema instead of the entry"
                continue

            if schema_class is not None:
                validation_errors = self.summarizer.last.schema_parser.validate_data(
                    parsed, schema_class.name
                )
                if validation_errors:
                    last_error = "; ".join(validation_errors[:3])
                    pm.warn_step(phase_id, step_id, f"Validation: {last_error}")
                    continue

            pm.done_step(phase_id, step_id, "Entry generated and validated")
            return parsed, None

        pm.warn_step(phase_id, step_id, f"All {max_retries + 1} attempts failed: {last_error}")
        return None, last_error

    def _container_item_schema(self, expected_type):
        """Return the schema class a container type declares (`list[X]` / `dict[str, X]`)."""
        for arg in getattr(expected_type, "__args__", None) or ():
            if isinstance(arg, ParsedSchemaClass):
                return arg
        return None

    def _container_item_errors(self, container, item_schema) -> list[str]:
        """Validate every item/value of `container` against `item_schema`."""
        errors: list[str] = []
        items = container.items() if isinstance(container, dict) else enumerate(container)
        for key, item in items:
            for err in self.summarizer.last.schema_parser.validate_data(item, item_schema.name):
                errors.append(f"[{key}] {err}")
        return errors

    def _warn_validation(self, errors: list[str], context_path: str, field_phase_id: str, pm) -> str:
        """Log a schema-validation failure and return the retry feedback string."""
        error_msg = "; ".join(errors[:3])
        log.error(f"{_ERROR}Validation errors for {context_path}: {errors}{_RESET}")
        pm.warn_step(field_phase_id, "perform_update", f"Validation error: {error_msg}")
        return f"Validation failed: {error_msg}"

    def _generate_field_update(
        self,
        item_name_prefix: str,
        field_name: str,
        current_value: Any,
        formatted_data: FormattedData,
        prompt_template_str: str,
        expected_type: type,
        target_schema_or_type: ParsedSchemaClass | None = None,
        keys: list = [],
        context_marker_path_override: str | None = None,
        entry_name_for_prompt: str | None = None,
    ) -> Any:
        """
        Request an updated value for a field from the LLM, parse and validate the response, and return the updated value (with retries on parse/validation failures).
        
        Attempts to assemble a prompt from `prompt_template_str`, call the LLM, and convert or validate the response to `expected_type`. Retries on parsing or schema validation errors up to a small limit; returns the original `current_value` if the update is aborted, a stop signal is received, or retries are exhausted.
        
        Parameters:
            item_name_prefix (str): Identifier or path prefix for the item being updated (used for prompt/context).
            field_name (str): Name of the specific field to update (empty when updating a whole branch).
            current_value (Any): Current value present in the data; used as a fallback and for context selection.
            formatted_data (FormattedData): Context wrapper used to mark and format the current data for the prompt.
            prompt_template_str (str): Template used to build the LLM prompt (may be augmented with validation feedback on retries).
            expected_type (type): The Python type the returned value should conform to (e.g., int, dict, list, or typing hints).
            target_schema_or_type (ParsedSchemaClass | None): Optional schema used to validate complex structured responses.
            keys (list): Path keys to the current data location (used when assembling the prompt).
            context_marker_path_override (str | None): Optional override path used for marking context instead of the default.
            entry_name_for_prompt (str | None): Optional entry name included in the prompt when generating new dictionary entries.
        
        Returns:
            The parsed and validated updated value (converted to the requested type when possible). If no valid update is produced, or on stop/error conditions, returns the original `current_value`.
        """
        try:
            context_path_for_marker = context_marker_path_override
            if context_path_for_marker is None:
                if isinstance(current_value, (dict, list)):
                    context_path_for_marker = item_name_prefix
                else:
                    context_path_for_marker = f"{item_name_prefix}.{field_name}"

            base_prompt = prompt_template_str
            max_retries = 2
            last_error = None
            phase_id = item_name_prefix.lower().replace(" ", "_")
            pm = self._phase_manager
            field_phase_id = f"{phase_id}.{field_name}".lower() if field_name is not None else phase_id
            field_phase_name = f"{item_name_prefix}.{field_name}" if field_name is not None else item_name_prefix

            def _done_field_phase(msg=None):
                if field_name is not None:
                    pm.done_phase(field_phase_id, msg)

            if field_name is not None:
                pm.start_phase(field_phase_id, field_phase_name)

            for attempt in range(max_retries + 1):
                if attempt > 0 and last_error:
                    error_feedback = f"\n\nThe previous attempt failed validation: {last_error}\nPlease correct the response."
                    effective_prompt = base_prompt + error_feedback
                    pm.warn_step(field_phase_id, "perform_update", f"Retry {attempt}/2: {last_error}")
                else:
                    effective_prompt = base_prompt
                    pm.update_step(field_phase_id, "perform_update", "Assembling prompt...")

                prompt = self._prompts._create_update_prompt(
                    item_name=item_name_prefix,
                    field_name=field_name,
                    formatted_data=formatted_data,
                    prompt_template_str=effective_prompt,
                    target_schema_or_type=target_schema_or_type,
                    entry_name=entry_name_for_prompt,
                    keys=keys,
                    indent=2,
                )

                current_custom_state = self.custom_state or {}
                llm_interaction_prompt = prompt + self._prompts._context_restatement(
                    formatted_data, item_name_prefix, keys, marker_paths=(item_name_prefix, context_path_for_marker)
                )

                text, stop = self.summarizer.generate_with_sse(
                    llm_interaction_prompt,
                    current_custom_state,
                    phase_id=field_phase_id,
                    step_id="perform_update",
                    history_path=self.history_path,
                    match_prefix_only=False,
                )

                try:
                    check_stop()
                except StopRequested:
                    log.info(
                        f"{_HILITE}Stop signal received during LLM value update generation for '{context_path_for_marker}'.{_RESET}"
                    )
                    _done_field_phase()
                    return current_value

                if stop:
                    _done_field_phase()
                    return current_value

                if not text.strip():
                    last_error = "The model returned an empty response."
                    pm.warn_step(field_phase_id, "perform_update", f"Retry {attempt}/2: {last_error}")
                    continue

                if _is_negative_verdict(text):
                    pm.warn_step(field_phase_id, "perform_update", "No update required (negative verdict).")
                    return current_value

                try:
                    if expected_type == int:
                        _done_field_phase()
                        return int(text)
                    if expected_type == float:
                        _done_field_phase()
                        return float(text)
                    if expected_type == bool:
                        _done_field_phase()
                        return text.strip().lower() in ["true", "yes", "1"]

                    if expected_type == list or (hasattr(expected_type, "__origin__") and expected_type.__origin__ is list):
                        stripped_text = strip_response(text)
                        try:
                            parsed_list = _tolerant_json_loads(stripped_text)
                            if isinstance(parsed_list, list):
                                item_schema = (
                                    None if isinstance(target_schema_or_type, ParsedSchemaClass)
                                    else self._container_item_schema(expected_type)
                                )
                                if item_schema is not None:
                                    item_errors = self._container_item_errors(parsed_list, item_schema)
                                    if item_errors:
                                        last_error = self._warn_validation(item_errors, context_path_for_marker, field_phase_id, pm)
                                        if attempt < max_retries:
                                            continue
                                        log.error(f"{_ERROR}Max retries reached, keeping the previous value.{_RESET}")
                                        _done_field_phase()
                                        return current_value
                                _done_field_phase()
                                return parsed_list
                            elif isinstance(parsed_list, dict):
                                return coerce_container_types(parsed_list, target_schema_or_type, self.schema_parser)
                            last_error = f"Response was valid JSON but not a list: '{stripped_text}'"
                            log.error(f"{_ERROR}LLM response for list field {context_path_for_marker}: {last_error}{_RESET}")
                            pm.warn_step(field_phase_id, "perform_update", f"Parse error: {last_error}")
                            continue
                        except json.JSONDecodeError:
                            is_list_of_str = False
                            if hasattr(expected_type, "__args__") and len(expected_type.__args__) == 1:
                                if expected_type.__args__[0] == str:
                                    is_list_of_str = True
                            if is_list_of_str:
                                _done_field_phase()
                                return [item.strip() for item in text.split(",")]
                            last_error = f"Response is not valid JSON and type is not list[str]: '{stripped_text}'"
                            log.error(f"{_ERROR}LLM response for list field {context_path_for_marker}: {last_error}{_RESET}")
                            pm.warn_step(field_phase_id, "perform_update", f"Parse error: {last_error}")
                            continue

                    if expected_type == dict or (hasattr(expected_type, "__origin__") and expected_type.__origin__ is dict):
                        stripped_text = strip_response(text)
                        try:
                            parsed_dict = _tolerant_json_loads(stripped_text)
                            if isinstance(parsed_dict, dict):
                                if isinstance(target_schema_or_type, ParsedSchemaClass):
                                    validation_errors = self.summarizer.last.schema_parser.validate_data(parsed_dict, target_schema_or_type.name)
                                else:
                                    item_schema = self._container_item_schema(expected_type)
                                    validation_errors = (
                                        self._container_item_errors(parsed_dict, item_schema) if item_schema is not None else []
                                    )
                                if validation_errors:
                                    last_error = self._warn_validation(validation_errors, context_path_for_marker, field_phase_id, pm)
                                    if attempt < max_retries:
                                        continue
                                    log.error(f"{_ERROR}Max retries reached, keeping the previous value.{_RESET}")
                                    _done_field_phase()
                                    return current_value
                                _done_field_phase()
                                return parsed_dict
                            else:
                                last_error = f"Response was valid JSON but not a dict: '{stripped_text}'"
                                log.error(f"{_ERROR}LLM response for dict field {context_path_for_marker}: {last_error}{_RESET}")
                                pm.warn_step(field_phase_id, "perform_update", f"Parse error: {last_error}")
                                continue
                        except json.JSONDecodeError:
                            last_error = f"Response is not valid JSON: '{stripped_text}'"
                            log.error(f"{_ERROR}LLM response for dict field {context_path_for_marker}: {last_error}{_RESET}")
                            pm.warn_step(field_phase_id, "perform_update", f"Parse error: {last_error}")
                            continue

                    # Try to parse as JSON for complex types
                    stripped_text = strip_response(text)
                    try:
                        parsed_value = _tolerant_json_loads(stripped_text)

                        if isinstance(target_schema_or_type, ParsedSchemaClass):
                            validation_errors = self.summarizer.last.schema_parser.validate_data(parsed_value, target_schema_or_type.name)
                            if validation_errors:
                                last_error = self._warn_validation(validation_errors, context_path_for_marker, field_phase_id, pm)
                                if attempt < max_retries:
                                    continue
                                log.error(f"{_ERROR}Max retries reached, keeping the previous value.{_RESET}")
                                _done_field_phase()
                                return current_value
                        _done_field_phase()
                        return parsed_value
                    except json.JSONDecodeError:
                        _done_field_phase()
                        return text

                except (ValueError, TypeError) as e:
                    last_error = f"Could not convert response to type {expected_type}: {e}"
                    log.info(f"{_ERROR}Could not convert LLM response '{text}' to type {expected_type} for {context_path_for_marker}: {e}{_RESET}")
                    pm.warn_step(field_phase_id, "perform_update", f"Type error: {last_error}")
                    if attempt >= max_retries:
                        _done_field_phase()
                        return current_value

            _done_field_phase()
            return current_value
        except Exception as e:
            log.error(f"{_ERROR}Error in _generate_field_update for {item_name_prefix}.{field_name}: {e}{_RESET}")
            traceback.print_exc()
            return current_value

    def _update_field(
        self,
        parent_item_name_prefix: str,
        parent_data_object: dict,
        field_name: str,
        field_value: Any,
        formatted_data: FormattedData,
        parent_schema_class: ParsedSchemaClass,
        field: ParsedSchemaField,
        keys: list = [],
        trigger_update: bool = False,
    ) -> Any:
        """Update a single field using the _generate_field_update method.
        Checks for overrides in parent_data_object for prompt templates.
        Determines the schema context for the prompt.

        Args:
            parent_item_name_prefix (str): Path to the parent object (e.g., "CharacterName").
            parent_data_object (dict): Actual data of the parent object.
            field_name (str): Name of the field to update (e.g., "description").
            field_value (Any): Current value of the field.
            formatted_data (FormattedData): Formatted data for LLM context.
            parent_schema_class (ParsedSchemaClass): Schema of the parent object.
            field (ParsedSchemaField): The field in question.
            keys (list, optional): Path keys to the parent object. Defaults to [].
            trigger_update (bool, optional): If True, allow LLM call. Defaults to False (opt-in).
        """
        if not trigger_update:
            log.info(f"{_GRAY}Skipping update for {parent_item_name_prefix}.{field_name} (trigger_update=False){_RESET}")
            return field_value
        prompt_template: str | None = self._get_effective_setting(
            parent_data_object, parent_schema_class, "update_prompt_template", field_name_context=field_name
        )

        if not prompt_template:
            if prompt_template == "":
                log.info(f"{_INPUT}Skipping update for {parent_item_name_prefix}.{field_name}{_RESET}")
                return field_value
            prompt_template = (
                f"Based on the most recent exchange, is the field '{{field_name}}' for item '{{item_name}}' inaccurate or incomplete?\n\n"
                f"Current value:\n```\n{{value}}\n```\n\n"
                f"Relevant Schema for '{{field_name}}':\n```json\n{{schema_snippet}}\n```\n\n"
                f"Example JSON structure for '{{field_name}}':\n```json\n{{example_json}}\n```\n\n"
                f"If yes, respond with the updated value for '{{field_name}}'.\n"
                f'If no, respond "UNCHANGED".\n'
                f'If unsure, respond "UNCHANGED".\n\n'
                f'REMEMBER: Respond *only* with the updated value or the word "UNCHANGED". Do not add explanations.'
            )
            log.info(
                f"{_INPUT}Using default structured prompt template with schema/example for {parent_item_name_prefix}.{field_name}{_RESET}"
            )

        updated_value = self._generate_field_update(
            item_name_prefix=parent_item_name_prefix,
            field_name=field_name,
            current_value=field_value,
            formatted_data=formatted_data,
            prompt_template_str=prompt_template,
            expected_type=field.type,
            target_schema_or_type=field.type,
            keys=keys,
        )

        log.info(f"{_INPUT}Updated {parent_item_name_prefix}.{field_name} from '''\n{_RESET}{field_value}{_INPUT}\n''' to '''\n{_BOLD}{updated_value}{_INPUT}\n'''{_RESET}")
        parent_data_object[field_name] = updated_value
        return updated_value
