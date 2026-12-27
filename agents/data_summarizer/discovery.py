"""New-entry discovery and entry selection (T4 extraction). _detect_and_add_new_entries_to_branch and _select_entries_to_update.
"""
from __future__ import annotations

import json

from ...utils.helpers import (
    _ERROR,
    _SUCCESS,
    _INPUT,
    _GRAY,
    _HILITE,
    _BOLD,
    _RESET,
    strip_response,
    render_jinja_template,
    _DEBUG,
    _WARNING,
    recursive_set,
    recursive_get,
    strip_response,
    format_str_or_jinja,
)

from ...runtime import check_stop, StopRequested

from ...utils.schema_parser import (
    ParsedSchemaClass,
)
from ...utils.subject_names import SUBJECTS, singularize

from ..formatted_data import FormattedData

from .parsing import (
    _normalize_entry_name,
    _resolve_dict_key,
    _tolerant_json_loads,
    _classify_new_entry_names,
    _new_entry_validation_feedback,
    _extract_entry_records,
    prune_unresolvable_referents,
)
from ...utils.log import log
from .turn import TurnCollaborator

if False:  # forward refs only
    pass


ADD_NEW_MAX_TOTAL_ENTRIES = 1000
ADD_NEW_QUERY_ATTEMPTS = 2


class Discovery(TurnCollaborator):
    """Entry discovery: add_new, archive checks and entry selection."""

    def __init__(self, turn, prompts, updates, reidentify, get_effective_setting):
        super().__init__(turn)
        self._prompts = prompts
        self._updates = updates
        self._reidentify = reidentify
        self._get_effective_setting = get_effective_setting

    def _scene_exchange_text(self) -> str:
        """The exchanges since the current scene's start message, as dialogue text.

        Used by the new-entry query so content narrated between scene turns is
        still offered for minting. Empty when no scene boundary is recorded.
        """
        cs = self.all_subjects_data.get(SUBJECTS.scene_key()) or {}
        start_msg = cs.get("_scene_start_message")
        history = getattr(self, "real_history", None) or []
        if not isinstance(start_msg, int) or start_msg <= 0 or not history:
            return ""
        start_idx = max(0, (start_msg - 1) // 2)
        span = [h for h in history[start_idx:] if isinstance(h, (list, tuple)) and len(h) == 2]
        if not span:
            return ""
        try:
            return self.summarizer.format_dialogue(self.custom_state, [list(h) for h in span], start_idx)
        except Exception:
            return ""

    def _resolve_reidentify_value(
        self,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        value: str,
    ) -> str | None:
        """Resolve a record value to a roster key, by key or by the entry's own alias.

        A resolved identity is often re-proposed in the wording the story uses
        rather than the canonical key ("the Examiner" for an entry already
        re-keyed to "Hesper Lowe"), so exact-key lookup alone would miss it and
        mint a second entry for the same being.
        """
        if value in data:
            return value
        alias_field = self._get_effective_setting(data, branch_schema_class, "alias_field") or "aliases"
        wanted = _normalize_entry_name(value)
        if not wanted:
            return None
        for key, entry in data.items():
            if not isinstance(entry, dict):
                continue
            aliases = entry.get(alias_field)
            if not isinstance(aliases, list):
                continue
            if any(_normalize_entry_name(a) == wanted for a in aliases if isinstance(a, str)):
                return key
        return None

    def _execute_mint_reidentify(
        self,
        branch_name: str,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        formatted_data,
        keys: list,
        new_name: str,
        old_key: str,
    ) -> bool:
        """Resolve a reidentify record from the new-entry query against the roster.

        The record states that the name the story just used (new_name) is a being
        the roster already tracks (old_key). The established entry is re-keyed to
        the name the story now uses and the old key rotates into its aliases;
        nothing is generated, because the entry already exists. Returns False only
        when the record cannot be applied (its value names no existing entry), so
        the caller falls back to minting the name.
        """
        resolved = self._resolve_reidentify_value(data, branch_schema_class, old_key)
        if resolved is None:
            log.info(f"{_WARNING}mint reidentify: value '{old_key}' is not an entry of '{branch_name}'; '{new_name}' will be minted.{_RESET}")
            return False
        if resolved != old_key:
            log.info(f"{_GRAY}mint reidentify: value '{old_key}' resolves to '{resolved}' in '{branch_name}'.{_RESET}")
        old_key = resolved
        if _normalize_entry_name(old_key) == _normalize_entry_name(new_name):
            log.info(f"{_GRAY}mint reidentify: '{new_name}' resolves to itself in '{branch_name}'; nothing to merge.{_RESET}")
            return True
        if new_name in data:
            # Both names are already entries, so the query caught a duplicate pair
            # after the fact. Keep the established entry and absorb the other name
            # as an alias rather than re-keying onto a taken key.
            self._reidentify._apply_reidentify(
                branch_name, data, branch_schema_class, formatted_data, keys,
                old_key=old_key, canonical=old_key, proposed=new_name,
            )
            return True
        self._reidentify._apply_reidentify(
            branch_name, data, branch_schema_class, formatted_data, keys,
            old_key=old_key, canonical=new_name, proposed=new_name,
        )
        return True

    def _detect_and_add_new_entries_to_branch(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        branch_schema_class: ParsedSchemaClass,
        new_query_template: str | None = None,
        new_entry_template: str | None = None,
        keys: list = [],
    ):
        """Handles querying for and adding new entries to a collection branch.

        Supports both dict-keyed branches ("Characters: dict[str, Character]")
        and list-typed branches ("Chapters: list[Chapter]"); list entries are
        deduped against their title-ish field values and appended in order.
        """
        field_origin = (
            getattr(branch_schema_class._field.type, "__origin__", None)
            if branch_schema_class.definition_type == "alias"
            else None
        )
        if field_origin not in (dict, list):
            return
        is_list_branch = field_origin is list

        new_query_template = new_query_template or self._get_effective_setting(
            data, branch_schema_class, "new_entry_query_prompt_template"
        )
        new_entry_template = new_entry_template or self._get_effective_setting(
            data, branch_schema_class, "new_entry_prompt_template"
        )

        if not new_query_template or not new_entry_template:
            log.info(
                f"{_GRAY}Missing new query or entry prompt template for '{branch_name}'. Skipping new entry addition.{_RESET}"
            )
            return

        # Gate: skip the query if the entity type has zero presence in the
        # relevance graph — no connected entities means no new ones to discover.
        if not self._prompts._branch_has_relevance_presence(branch_name):
            log.info(f"{_GRAY}add_new_query: no {branch_name} entities in relevance graph; skipping query.{_RESET}")
            return

        log.info(f"{_INPUT}Querying for new entries to add to '{branch_name}'...{_RESET}")

        # Step 1: Query for names of new entries.
        # add_new fires on scene turns only, so "the latest exchange" would miss
        # everything narrated between two scene boundaries; the query therefore
        # carries the exchanges of the current scene (real_history is the
        # authoritative one — custom_state's internal history is artificial).
        scene_exchanges = self._scene_exchange_text()
        subject_name = branch_name.split(".")[0]
        routing_guide = self._prompts._build_subject_routing_guide(subject_name)
        query_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",  # Not specific to a field
            formatted_data=formatted_data,
            prompt_template_str=new_query_template,
            target_schema_or_type=branch_schema_class,
            keys=keys,
            scene_exchanges=scene_exchanges,
        )
        if scene_exchanges:
            query_prompt = (f"{routing_guide}\n\n{query_prompt}\n\n"
                            f"EXCHANGES OF THE CURRENT SCENE (from its start to now):\n{scene_exchanges}")
        else:
            query_prompt = f"{routing_guide}\n\n{query_prompt}"

        query_stopping_strings = ["NO", "[]", "{}"]
        if is_list_branch:
            # _classify_new_entry_names reads dict keys/aliases; list branches
            # dedupe against each entry's title-ish field instead.
            data_for_dedupe = {}
            for entry in data:
                if isinstance(entry, dict):
                    for name_key in ("title", "name", "formal_name", "id"):
                        val = entry.get(name_key)
                        if isinstance(val, str) and val.strip():
                            data_for_dedupe[val.strip()] = entry
                            break
        else:
            data_for_dedupe = data

        feedback = ""
        reidentify_map: dict = {}
        new_entry_names: list = []
        for attempt in range(ADD_NEW_QUERY_ATTEMPTS):
            attempt_prompt = f"{query_prompt}\n\n{feedback}" if feedback else query_prompt
            llm_query_response, stop_reason = self.summarizer.generate_using_tgwui(
                prompt=attempt_prompt,
                state=self.custom_state or {},
                history_path=self.history_path,
                stopping_strings=query_stopping_strings,
                match_prefix_only=True,
                phase_id=str(branch_name).lower().replace(" ", "_"),
                step_id="add_new_query",
            )

            try:
                check_stop()
            except StopRequested:
                return
            stripped_response = strip_response(llm_query_response).strip()
            if (stop_reason and stop_reason in query_stopping_strings) or stripped_response in query_stopping_strings:
                log.info(f"{_GRAY}LLM indicates no new entries for '{branch_name}'.{_RESET}")
                return

            # Entity maps answer with one typed record per name (identity revealed /
            # merge vs genuinely new); every other branch still answers with a flat
            # array, and one parser covers both shapes.
            reidentify_map, new_entry_names, structured = _extract_entry_records(llm_query_response)
            if not new_entry_names and not reidentify_map:
                if structured:
                    log.info(f"{_GRAY}LLM indicates no new entries for '{branch_name}'.{_RESET}")
                else:
                    log.info(
                        f"{_ERROR}Failed to extract new entry names for '{branch_name}' from LLM response "
                        f"(expected a JSON array of names): {llm_query_response}{_RESET}"
                    )
                return

            # A proposal that names an existing key or alias is a validation error the
            # model can fix: it must answer a reidentify record for that entity, never
            # re-mint it. One retry carries the feedback; the deterministic filter stays
            # the backstop for whatever it still repeats.
            _kept, _rejected = _classify_new_entry_names(new_entry_names, data_for_dedupe)
            if _rejected and attempt + 1 < ADD_NEW_QUERY_ATTEMPTS:
                feedback = _new_entry_validation_feedback(_rejected)
                log.info(
                    f"{_WARNING}add_new: {len(_rejected)} proposed name(s) for '{branch_name}' "
                    f"already exist; re-querying with validation feedback.{_RESET}"
                )
                continue
            break

        if reidentify_map:
            merged = {}
            for new_name, old_key in reidentify_map.items():
                try:
                    check_stop()
                except StopRequested:
                    return
                if self._execute_mint_reidentify(
                    branch_name, data, branch_schema_class, formatted_data, keys, new_name, old_key
                ):
                    merged[new_name] = old_key
                else:
                    # The record names no existing entry, so the name itself may
                    # still be new: mint it through the guarded path below.
                    new_entry_names.append(new_name)
            if merged:
                log.info(f"{_SUCCESS}Identity resolved in '{branch_name}': {merged}{_RESET}")

        if not new_entry_names:
            return
        log.info(f"{_SUCCESS}Identified potential new entries for '{branch_name}': {new_entry_names}{_RESET}")

        # Deterministic dedupe + growth cap guard against fabricated micro-entries
        if len(data) >= ADD_NEW_MAX_TOTAL_ENTRIES:
            log.info(
                f"{_GRAY}add_new: '{branch_name}' already has {len(data)} entries (>= {ADD_NEW_MAX_TOTAL_ENTRIES}); skipping.{_RESET}"
            )
            return
        if is_list_branch:
            # _classify_new_entry_names reads dict keys/aliases; list branches
            # dedupe against each entry's title-ish field instead.
            data_for_dedupe = {}
            for entry in data:
                if isinstance(entry, dict):
                    for name_key in ("title", "name", "formal_name", "id"):
                        val = entry.get(name_key)
                        if isinstance(val, str) and val.strip():
                            data_for_dedupe[val.strip()] = entry
                            break
        else:
            data_for_dedupe = data
        filtered_names, rejected_names = _classify_new_entry_names(new_entry_names, data_for_dedupe)
        for _rej in rejected_names:
            if _rej["reason"] == "existing_alias":
                log.info(f"{_GRAY}add_new: skipping '{_rej['name']}' (known alias of an existing entry).{_RESET}")
            else:
                log.info(f"{_GRAY}add_new: skipping '{_rej['name']}' (near-duplicate of existing entry).{_RESET}")
        if not filtered_names:
            log.info(f"{_GRAY}add_new: all {len(new_entry_names)} proposed entries for '{branch_name}' were duplicates; skipping.{_RESET}")
            return
        if len(filtered_names) < len(new_entry_names):
            log.info(
                f"{_GRAY}add_new: dedupe kept {len(filtered_names)}/{len(new_entry_names)} proposed entries for '{branch_name}'.{_RESET}"
            )
        new_entry_names = filtered_names

        # Pre-mint reidentify gate. The deterministic filter cannot see a
        # non-contiguous partial restatement of an existing name ("Master Vance"
        # for "Master Orrel Vance"), which would otherwise mint a second entry for
        # one entity. The gate arbitrates identity; the merge itself is mechanical.
        if not is_list_branch:
            merged = []
            for entry_name in new_entry_names:
                try:
                    check_stop()
                except StopRequested:
                    return
                if self._reidentify._reidentify_check(
                    branch_name, data, branch_schema_class, formatted_data, keys, entry_name
                ) is None:
                    merged.append(entry_name)
            new_entry_names = merged
            if not new_entry_names:
                log.info(f"{_GRAY}add_new: every proposed entry for '{branch_name}' merged into an existing entry.{_RESET}")
                return

        # Step 2: Generate data for each new entry
        value_schema_class = None
        field_args = getattr(branch_schema_class._field.type, "__args__", ()) or ()
        value_schema_class = next(
            (arg for arg in field_args if isinstance(arg, ParsedSchemaClass)), None
        )

        if not value_schema_class:
            log.info(f"{_ERROR}Could not determine value schema for new entries in '{branch_name}'. Skipping generation.{_RESET}")
            return

        for entry_name in new_entry_names:
            try:
                check_stop()
            except StopRequested:
                return
            log.info(f"{_INPUT}Generating data for new entry '{entry_name}' in '{branch_name}'...{_RESET}")

            entry_generation_prompt = self._prompts._create_update_prompt(
                item_name=branch_name,
                field_name="",
                formatted_data=formatted_data,
                prompt_template_str=new_entry_template,
                target_schema_or_type=value_schema_class,
                entry_name=entry_name,
                keys=keys,
            )
            # Universal anti-echo guard: the schema/example blocks sit right
            # before the generation boundary, and a small-active model can
            # latch onto them and reproduce the JSONSchema instead of the
            # entry. Applies to every new-entry call regardless of subject.
            entry_generation_prompt += (
                "\n\nIMPORTANT: Output ONLY the new entry's JSON data — a fresh object "
                f"for '{entry_name}'. Never reproduce the schema definition, the example "
                "JSON, or any other text from this prompt."
            )

            new_entry_data, last_error = self._updates._generate_validated_entry(
                prompt=entry_generation_prompt,
                schema_class=value_schema_class,
                phase_id=str(branch_name).lower().replace(" ", "_"),
                step_id="add_new",
            )
            try:
                check_stop()
            except StopRequested:
                return
            if new_entry_data is None:
                log.info(
                    f"{_ERROR}add_new: all attempts failed for entry '{entry_name}' "
                    f"in '{branch_name}'; skipping entry (last error: {last_error}).{_RESET}"
                )
                continue

            # Unwrap if the LLM wrapped the entry in a parent object
            # keyed by the branch name (e.g. {"events": {...}}).
            if len(new_entry_data) == 1:
                wrapper_key = next(iter(new_entry_data))
                if wrapper_key in (branch_name, branch_name.split(".")[-1]) and isinstance(new_entry_data[wrapper_key], dict):
                    log.info(f"{_DEBUG}Unwrapping parent key '{wrapper_key}' from new entry '{entry_name}'.{_RESET}")
                    new_entry_data = new_entry_data[wrapper_key]

            current_message_node = self._prompts._resolve_current_message_node()
            _start_field = SUBJECTS.archive_field("start", "start")
            if _start_field in new_entry_data:
                new_entry_data[_start_field]["_message_node"] = current_message_node
            if is_list_branch and not any(
                isinstance(new_entry_data.get(k), str) and new_entry_data.get(k, "").strip()
                for k in ("title", "name", "formal_name", "id")
            ):
                # Keep list entries addressable by their proposed title even
                # if the model omitted the field.
                new_entry_data[SUBJECTS.archive_field("key", "title")] = entry_name
            log.info(f"{_DEBUG}Auto-set '_message_node' to '{current_message_node}' for new entry '{entry_name}'.{_RESET}")
            prune_unresolvable_referents(
                value_schema_class, new_entry_data, self.all_subjects_data, self._turn_new_entries,
                log_fn=lambda m: log.info(f"{_GRAY}[{branch_name}] Referent prune (mint): {m}{_RESET}"),
            )

            if is_list_branch:
                data.append(new_entry_data)
                expanded_data = recursive_get(formatted_data.data, keys, default=None)
                # Guard aliasing: formatted_data may share the list object,
                # and unlike dict assignment a mirrored append duplicates.
                if isinstance(expanded_data, list) and expanded_data is not data:
                    expanded_data.append(new_entry_data)
            else:
                _existing_norm = {_normalize_entry_name(k) for k in data.keys()}
                if _normalize_entry_name(entry_name) in _existing_norm:
                    log.info(
                        f"{_ERROR}add_new: '{entry_name}' already exists in '{branch_name}'; refusing to overwrite.{_RESET}"
                    )
                    continue
                log.info(f"{_DEBUG}[add_new] SET data['{entry_name}'] branch={branch_name} existing_keys={list(data.keys())}{_RESET}")
                data[entry_name] = new_entry_data
                expanded_data: dict = recursive_get(formatted_data.data, keys, default=None)
                expanded_data[entry_name] = new_entry_data
            self._new_entry_names.setdefault(branch_name, set()).add(entry_name)
            self._turn_new_entries.setdefault(branch_name.split(".")[0], set()).add(entry_name)
            log.info(f"\r{_SUCCESS}Successfully added new entry '{entry_name}' to '{branch_name}'.{_RESET}")

            # Content gate: the description that just got generated is the only
            # bridge between two names sharing no tokens, so the identity check
            # for that class of duplicate can only run after the write.
            if not is_list_branch:
                survivor = self._reidentify._post_mint_identity_merge(
                    branch_name, data, branch_schema_class, formatted_data, keys, entry_name, new_entry_data
                )
                if survivor is not None:
                    log.info(f"{_HILITE}add_new: '{entry_name}' resolved to '{survivor}'; no second entry minted.{_RESET}")

        recursive_set(formatted_data.data, keys, data)
        return data

    def _archive_boundary_entry(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        branch_schema_class: ParsedSchemaClass,
        keys: list,
    ) -> dict:
        """Archive a completed narrative boundary (scene, chapter, or arc).

        Programmatic first pass: render the schema's `*_archive_template`
        (Jinja2) against known state to build a pre-filled entry. LLM second
        pass: the entry is passed as `{{ temp_data }}` in the prompt; the LLM
        names it and fills narrative fields.
        """
        current_scene = self.all_subjects_data.get(SUBJECTS.scene_key(), {})
        if not current_scene:
            log.warning(f"{_WARNING}_archive_boundary: no current_scene data; skipping.{_RESET}")
            return data

        # Generic template variables: current_scene + the branch's own data
        # (named after the branch's last path segment, e.g. "chapters", "arcs", "scenes").
        # Templates compute span/participants inline via Jinja.
        # Dict branches are passed as a list of values so `| last` works in Jinja.
        branch_key = branch_name.lower().split(".")[-1]
        branch_data = list(data.values()) if isinstance(data, dict) else data
        template_vars = {SUBJECTS.scene_key(): current_scene, branch_key: branch_data}
        archive_tpl_key = "archive_template"
        _defaults = branch_schema_class.defaults or {}
        key_field = _defaults.get("key_field", SUBJECTS.archive_field("key", "title"))

        # Render the programmatic base entry
        archive_tpl = (branch_schema_class.defaults or {}).get(archive_tpl_key)
        if not archive_tpl:
            log.warning(f"{_WARNING}_archive_boundary: no {archive_tpl_key} in schema; skipping.{_RESET}")
            return data

        temp_data_str = format_str_or_jinja(archive_tpl, **template_vars)
        try:
            temp_data = json.loads(temp_data_str)
        except json.JSONDecodeError as e:
            log.warning(f"{_WARNING}_archive_boundary: rendered template is not valid JSON: {e}. Skipping.{_RESET}")
            return data

        # Derive the entry key from the programmatic name (will be overwritten by LLM)
        programmatic_name = temp_data.get(key_field, f"{branch_name.title()} ?")
        # A name still carrying the rendered placeholder's prefix was never replaced by
        # the LLM; take the prefix from the rendered name itself so it needs no table.
        _prog = str(programmatic_name)
        placeholder_prefix = (_prog.split("#")[0] + "#") if "#" in _prog else ""

        # Build span_context: one-line summaries of the entries this archive covers
        span_context = ""
        _defaults = branch_schema_class.defaults or {}
        span_source = _defaults.get("span_source")
        span_end_field = _defaults.get("span_end_field")
        if span_source and span_end_field:
            span_start_field = span_end_field.replace("_ending_", "_starting_")
            span_entries = self.all_subjects_data.get(SUBJECTS.archive_key(), {}).get(span_source, {})
            if not isinstance(span_entries, dict):
                span_entries = {}
            span_list = list(span_entries.values())
            s = temp_data.get(span_start_field)
            e = temp_data.get(span_end_field)
            if s and e and isinstance(s, int) and isinstance(e, int):
                selected = span_list[s - 1:e]
                if selected:
                    span_context = "\n".join(
                        f"- {v.get(SUBJECTS.archive_field('key', 'title'), '?')}: {v.get(SUBJECTS.archive_field('text', ['summary'])[0], '')}"
                        for v in selected
                    )

        # Build the LLM refine prompt using the schema's new_entry_prompt_template
        new_entry_template = (branch_schema_class.defaults or {}).get("new_entry_prompt_template")
        if not new_entry_template:
            log.warning(f"{_WARNING}_archive_boundary: no new_entry_prompt_template; storing programmatic entry as-is.{_RESET}")
            data[programmatic_name] = temp_data
            recursive_set(formatted_data.data, keys, data)
            return data

        # Resolve schema snippet and example for the prompt
        value_schema_class = None
        if branch_schema_class.definition_type == "alias":
            wrapped = branch_schema_class._field.type
            if hasattr(wrapped, "__origin__") and wrapped.__origin__ is dict:
                value_schema_class = wrapped.__args__[1] if wrapped.__args__ else None

        refine_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",
            formatted_data=formatted_data,
            prompt_template_str=new_entry_template,
            target_schema_or_type=value_schema_class or branch_schema_class,
            entry_name=programmatic_name,
            keys=keys,
            temp_data=temp_data_str,
            span_context=span_context,
        )

        # LLM refine with validation retry; fail-open to programmatic entry
        refined, _ = self._updates._generate_validated_entry(
            prompt=refine_prompt,
            schema_class=value_schema_class,
            phase_id=str(branch_name).lower().replace(" ", "_"),
            step_id=f"archive_{branch_key}",
        )
        try:
            check_stop()
        except StopRequested:
            # Fail-open: store the programmatic entry
            data[programmatic_name] = temp_data
            recursive_set(formatted_data.data, keys, data)
            return data

        if not isinstance(refined, dict) or not refined:
            refined = temp_data

        # Unwrap if LLM wrapped in parent key
        if len(refined) == 1:
            wk = next(iter(refined))
            if wk in (branch_name, branch_name.split(".")[-1]) and isinstance(refined[wk], dict):
                refined = refined[wk]

        # Derive final key from the LLM's name/title
        final_name = refined.get(key_field, programmatic_name)
        if not final_name or (placeholder_prefix and str(final_name).startswith(placeholder_prefix)):
            final_name = programmatic_name
        # The Scenes template ships its own placeholder title, so the guard above can
        # still land on a placeholder; fall back to a deterministic unit name rather
        # than committing "SCENE #N — REPLACE..." as a dict key.
        if placeholder_prefix and str(final_name).startswith(placeholder_prefix):
            unit = singularize(branch_key)
            numbering = _defaults.get("numbering_field")
            n = int(current_scene.get(numbering) or 0) if numbering else 0
            # The counter is absent until the scene-turn stamp runs (population
            # creates current_scene without it); the branch's own entry count is
            # then the best available position, and a placeholder is never a key.
            if not n:
                n = len([k for k in data if not str(k).startswith("_")]) + 1
            final_name = f"{unit.capitalize()} {n}"
            refined[key_field] = final_name

        # Stamp message nodes (schema-driven). `end` is the current message; `start` is the
        # boundary just after the previous unit's end — the engine knows it and the LLM
        # never can, and stamping start with the current node collapsed every scene range
        # to a single message, leaving the anchor hop with nothing to scan.
        if _defaults.get("stamp_message_node"):
            current_message_node = self._prompts._resolve_current_message_node()
            _start_field = SUBJECTS.archive_field("start", "start")
            if _start_field in refined and isinstance(refined[_start_field], dict):
                start_node = self._resolve_boundary_start_node(data, current_scene)
                refined[_start_field]["_message_node"] = start_node or current_message_node

        # Ordinal of this unit within its own branch. The entries carry no number of
        # their own, so a consumer reading one cannot tell how many units precede it
        # (which is what made scenes_since subtract a None). Entry count + 1 is
        # unit-agnostic and archival entries are append-only, so the position is stable.
        number_field = _defaults.get("unit_number_field")
        if number_field:
            refined[number_field] = len([k for k in data if not str(k).startswith("_")]) + 1

        # Restore structural fields from the programmatic template (LLM may null or corrupt them)
        for key in temp_data:
            if key.startswith("_") and temp_data[key] is not None:
                refined[key] = temp_data[key]

        # A reused title would silently overwrite the earlier entry and orphan its
        # messages from every scene range; disambiguate the key instead (the title
        # field keeps what the LLM wrote).
        if final_name in data:
            base_name = final_name
            suffix = 2
            while f"{base_name} ({suffix})" in data:
                suffix += 1
            final_name = f"{base_name} ({suffix})"
            log.info(
                f"{_WARNING}Archive title '{base_name}' already exists; storing as '{final_name}'"
                f" to avoid overwriting the earlier entry.{_RESET}"
            )

        prune_unresolvable_referents(
            value_schema_class, refined, self.all_subjects_data, self._turn_new_entries,
            log_fn=lambda m: log.info(f"{_GRAY}[{branch_name}] Referent prune (archive): {m}{_RESET}"),
        )
        data[final_name] = refined
        expanded_data = recursive_get(formatted_data.data, keys, default=None)
        if isinstance(expanded_data, dict):
            expanded_data[final_name] = refined
        recursive_set(formatted_data.data, keys, data)
        self._new_entry_names.setdefault(branch_name, set()).add(final_name)
        self._turn_new_entries.setdefault(branch_name.split(".")[0], set()).add(final_name)
        log.info(f"{_SUCCESS}Archived {branch_key[:-1] if branch_key != 'scenes' else 'scene'} '{final_name}' to '{branch_name}'.{_RESET}")
        return data

    def _resolve_boundary_start_node(self, data: dict, current_scene: dict) -> str | None:
        """Message node where the unit being archived began.

        Ground truth is the previously archived unit's end node plus one, so ranges chain
        without gaps (a chapter derives from the last chapter, an arc from the last arc).
        The first unit in an empty container falls back to the scene's own start tracker,
        then to the first message.
        """
        last_entry = next(
            (
                v
                for k, v in reversed(list(data.items()))
                if not k.startswith("_") and isinstance(v, dict)
            ),
            None,
        )
        if last_entry:
            end_node = SUBJECTS.range_node(last_entry, "end")
            if end_node:
                try:
                    return f"{int(str(end_node).split('_')[0]) + 1}_1_1"
                except (ValueError, IndexError):
                    pass
        scene_start = current_scene.get("_scene_start_message")
        if scene_start is not None:
            try:
                return f"{int(scene_start)}_1_1"
            except (ValueError, TypeError):
                pass
        return "1_1_1"

    def _handle_check_archive(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        branch_schema_class: ParsedSchemaClass,
        keys: list,
    ) -> dict:
        """Schema-driven archive boundary handler.

        Replaces check_and_archive_chapter/arc. All configuration is read
        from branch_schema_class.defaults.
        """
        d = branch_schema_class.defaults or {}

        # 1. Span-aware cadence gate
        span_source: str = d.get("span_source")
        span_count = 0
        span_digest = "(no archived entries yet)"
        if span_source:
            end_field = d["span_end_field"]
            child_unit = span_source
            suggested_min = int(d.get(f"suggested_min_{child_unit}", 1))
            suggested_max = int(d.get(f"suggested_max_{child_unit}", suggested_min))
            hard_max = int(d.get(f"max_{child_unit}_before_required", suggested_min))
            hard_min = int(d.get(f"hard_min_{child_unit}", suggested_min))

            # Current position in the span source (e.g. _scene_number for chapters, _chapter_number for arcs)
            span_num_field = f"_{span_source.removesuffix('s')}_number"
            current_scene_data = self.all_subjects_data.get(SUBJECTS.scene_key(), {})
            current_num = int(current_scene_data.get(span_num_field, 1))

            # Last boundary from the most recent entry in THIS branch (e.g. last chapter's ending_scene)
            last_boundary = 0
            if data:
                last_entry = next(
                    (v for k, v in reversed(data.items()) if not k.startswith("_")), None
                )
                if isinstance(last_entry, dict):
                    last_boundary = int(last_entry.get(end_field, 0) or 0)

            span_count = max(0, current_num - last_boundary)

            # Build span digest: last N entries from the span source
            source_data = self.all_subjects_data.get(SUBJECTS.archive_key(), {}).get(span_source, {})
            if isinstance(source_data, dict):
                entries = [(k, v) for k, v in source_data.items() if not k.startswith("_")]
            elif isinstance(source_data, list):
                entries = [(str(i), v) for i, v in enumerate(source_data)]
            else:
                entries = []

            # Take the last span_count entries (most recent)
            span_entries = entries[-span_count:] if span_count > 0 else []
            span_lines = []
            for idx, (name, entry) in enumerate(span_entries, start=1):
                _text_field = SUBJECTS.archive_field("text", ["summary"])[0]
                summary = str(entry.get(_text_field, ""))[:160] if isinstance(entry, dict) else ""
                span_lines.append(f"{child_unit.capitalize()} {idx}: {name} - {summary}")
            span_digest = "\n".join(span_lines) if span_lines else "(no archived entries yet)"

            if span_count < hard_min:
                log.info(f"{_GRAY}Archive gate: {span_count} {child_unit} since last boundary < hard_min {hard_min}. Skipping.{_RESET}")
                return data

        # 2. Gate check LLM call (skip if no template, forced, or hard limit reached)
        gate_template = d.get("gate_check_prompt_template")
        force = self._check_force_override(d.get("numbering_field"))
        if force:
            log.info(f"{_BOLD}Forcing archive via override.{_RESET}")
        elif gate_template and span_source and span_count < hard_max:
            # Render gate prompt with span data
            unit_label = span_source  # "scenes" or "chapters"
            total_count = len([k for k in self.all_subjects_data.get(SUBJECTS.archive_key(), {}).get(unit_label, {}) if not k.startswith("_")])
            digest_key = "span_digest" if unit_label == "scenes" else "chapters_digest"
            gate_vars = {
                f"{unit_label}_in_" + ("arc" if unit_label == "chapters" else "chapter"): span_count,
                f"{unit_label}_count": total_count,
                "suggested_min": suggested_min,
                "suggested_max": suggested_max,
                f"max_{unit_label}_before_required": hard_max,
                digest_key: span_digest,
            }
            gate_prompt = render_jinja_template(gate_template, **gate_vars)

            log.info(f"{_INPUT}Archive gate check ({unit_label}: {span_count})...{_RESET}")
            current_custom_state = self.custom_state or {}
            llm_response, stop_reason = self.summarizer.generate_using_tgwui(
                prompt=gate_prompt,
                state=current_custom_state,
                history_path=self.history_path,
                stopping_strings=["YES", "NO"],
                match_prefix_only=True,
                phase_id=branch_name.lower().split(".")[-1],
                step_id="check_archive",
            )

            response_upper = strip_response(llm_response).upper().strip()
            should_archive = "YES" in response_upper or (stop_reason and "YES" in stop_reason.upper())
            if not should_archive:
                log.info(f"{_GRAY}Archive gate: LLM says NO (response: {llm_response[:50]}...). Continuing.{_RESET}")
                return data

        # 3. Archive
        prev_len = len(data)
        data = self._archive_boundary_entry(
            branch_name, data, formatted_data, branch_schema_class, keys
        )

        # 4. Numbering increment (only on successful archive)
        num_field = d.get("numbering_field")
        if num_field and len(data) > prev_len:
            current_scene = self.all_subjects_data.get(SUBJECTS.scene_key(), {})
            current_scene[num_field] = current_scene.get(num_field, 1) + 1
            # Track where the new unit starts, so templates can derive
            # relative counts (e.g. scenes_in_chapter) without Python.
            unit = num_field.lstrip("_").removesuffix("_number")
            child_unit = (d.get("span_source") or "").removesuffix("s")
            if child_unit:
                start_field = f"_{unit}_start_{child_unit}"
                child_num = current_scene.get(f"_{child_unit}_number", 1)
                current_scene[start_field] = child_num

        return data

    def _check_force_override(self, numbering_field: str | None) -> bool:
        """Check for a force-override flag on summarizer.last."""
        if not numbering_field or not self.summarizer.last:
            return False
        # _chapter_number → force_next_chapter, _arc_number → force_next_arc
        unit = numbering_field.lstrip("_").replace("_number", "")
        force_attr = f"force_next_{unit}"
        return bool(getattr(self.summarizer.last, force_attr, False))


    def _select_entries_to_update(
        self,
        branch_name: str,
        data: dict,
        formatted_data: FormattedData,
        map_schema_class: ParsedSchemaClass,
        config: dict | None,
        keys: list,
    ):
        """Ask the map which of its existing entries plausibly need updating this pass.

        Filters the per-entry loop in `_traverse_structure`: only whitelisted
        entries run their triggers. Fail-open: any error, a map below the
        min-size guard, or a missing template leaves the whitelist None = run
        all. Entries added by `add_new` this pass are always included (they
        need initial population). An empty selection = skip all per-entry
        updates (the whole-map "nothing changed" win case).
        """
        if not isinstance(data, dict):
            self._entry_whitelists[branch_name] = None
            return

        config = config or {}
        min_size = int(config.get("min_size", (map_schema_class.defaults or {}).get("select_entries_min_size", 4)) or 4)
        if len(data) < min_size:
            log.info(
                f"{_GRAY}select_entries_to_update: '{branch_name}' has {len(data)} entries "
                f"(< {min_size}); running all.{_RESET}"
            )
            self._entry_whitelists[branch_name] = None
            return

        template_key = config.get("prompt_template") or "select_entries_to_update_prompt_template"
        sel_template = self._get_effective_setting(
            data, map_schema_class, template_key, override_config=config
        )
        if not sel_template:
            log.info(f"{_GRAY}select_entries_to_update: no template for '{branch_name}'; running all.{_RESET}")
            self._entry_whitelists[branch_name] = None
            return

        selection_prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",
            formatted_data=formatted_data,
            prompt_template_str=sel_template,
            target_schema_or_type=map_schema_class,
            keys=keys,
        )

        llm_response, _ = self.summarizer.generate_with_sse(
            prompt=selection_prompt,
            state=self.custom_state or {},
            phase_id=branch_name.lower().replace(" ", "_"),
            step_id="select_entries",
            history_path=self.history_path,
        )
        try:
            check_stop()
        except StopRequested:
            self._entry_whitelists[branch_name] = None
            return

        stripped = strip_response(llm_response)
        # The template demands a bare JSON array. Require the raw response to
        # look like one AND to parse as a flat string list, else fail open —
        # json_repair can "repair" garbage into nested structures (e.g.
        # '{{{{ NOT JSON ]]]' -> [[[['NOT JSON']]]]) that must NOT be treated
        # as an (empty) selection.
        if not stripped.lstrip().startswith("["):
            log.info(
                f"{_WARNING}select_entries_to_update: response for '{branch_name}' is not a JSON "
                f"array ({llm_response[:120]!r}); running all.{_RESET}"
            )
            self._entry_whitelists[branch_name] = None
            return
        try:
            parsed = _tolerant_json_loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, list) or not all(isinstance(n, str) for n in parsed):
            log.info(
                f"{_WARNING}select_entries_to_update: unparseable response for '{branch_name}' "
                f"({llm_response[:120]!r}); running all.{_RESET}"
            )
            self._entry_whitelists[branch_name] = None
            return

        resolved: set[str] = set()
        for name in parsed:
            key = _resolve_dict_key(data, name)
            if key is not None:
                resolved.add(key)
        self._entry_whitelists[branch_name] = resolved
        shown = sorted(resolved)[:8]
        log.info(
            f"{_SUCCESS}select_entries_to_update '{branch_name}': {len(resolved)}/{len(data)} entries selected "
            f"({shown}{'...' if len(resolved) > 8 else ''}).{_RESET}"
        )
