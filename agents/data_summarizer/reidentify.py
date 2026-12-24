"""Pre-mint entity re-identification: one entity must not become two entries.

The deterministic dedupe refuses exact, alias and contiguous-containment matches.
A *non-contiguous* partial restatement of an existing name ("Master Vance" against
"Master Orrel Vance") survives it and mints a second entry for the same person,
which then competes for retrieval relevance and contradicts itself in the judge's
fact checks. The collision signal is a token-subset relation (parsing.py); this
module asks the LLM to arbitrate identity and executes the merge mechanically —
the same division of labour as `check_archive`.
"""

from __future__ import annotations

from ...utils.helpers import (
    recursive_get,
    _GRAY,
    _HILITE,
    _RESET,
    _SUCCESS,
    _WARNING,
    strip_response,
)

from ...runtime import check_stop, StopRequested

from ...utils.schema_parser import ParsedSchemaClass

from .parsing import (
    _description_candidates,
    _is_negative_verdict,
    _reidentify_candidates,
    _rewrite_entity_references,
)
from ...utils.log import log
from .turn import TurnCollaborator

BRIEF_ENTRY_CHARS = 400
CANONICAL_NAME_MAX_CHARS = 64
DESCRIPTION_SCAN_DEFAULT_FIELDS = ("description",)
# Measured: the true duplicate scores 0.61/0.53 post-mint and the runner-up 0.18/0.24,
# while the naming-sibling pair the veto drops scores 0.86+. 0.30 sits below every
# measured duplicate and above the noise floor (0.11-0.14) a scene narration scores.
POST_MINT_SCAN_FLOOR = 0.30


def _canonical_name_from(response: str) -> str:
    """Reduce a gate response to the entry key it names, or "" when it is not one.

    The gate is asked for a bare name, but a small model will quote it, add a
    trailing period, or explain itself. An entry key is a single short line, so
    anything longer than that is a refusal to commit to a name — and keeping it
    would mint a prose sentence as a dict key.
    """
    text = (response or "").strip()
    if not text:
        return ""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    first = first.strip("\"'`").rstrip(".,;:")
    if len(first) > CANONICAL_NAME_MAX_CHARS:
        return ""
    return " ".join(first.split())


class Reidentify(TurnCollaborator):
    """Identity re-identification and post-mint merge for newly added entries."""

    def __init__(self, turn, prompts, get_effective_setting):
        super().__init__(turn)
        self._prompts = prompts
        self._get_effective_setting = get_effective_setting

    """Rename/merge arbitration for minted entry names (rename and merge are one primitive)."""

    def _brief_entry_view(self, entry: dict) -> str:
        """Compact identity view of an existing entry for the gate prompt.

        Reads whatever the entry carries — no field names are assumed, so the
        same view serves characters, groups and elements.
        """
        if not isinstance(entry, dict):
            return ""
        parts = []
        for key, value in entry.items():
            if key.startswith("_") or isinstance(value, (dict, list)):
                continue
            parts.append(f"{key}: {value}")
        view = "; ".join(parts)
        return view[:BRIEF_ENTRY_CHARS]

    def _reidentify_candidate_set(
        self,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        entry_name: str,
    ) -> tuple[list[str], dict[str, float]]:
        """Name-subset candidates plus, when enabled, content-overlap candidates.

        The description scan is opt-in (`reidentify_description_scan`, default off) because
        its only claim is candidate *proposal*: the probe that justified it could not separate
        a real duplicate from a sibling on score alone, so the gate still arbitrates. The
        identity fields are schema-declared (`identity_fields`, defaulting to description),
        so the same code serves characters, groups and elements.
        """
        names = _reidentify_candidates(data, entry_name)
        content: dict[str, float] = {}
        config = getattr(self.summarizer, "config", None) or {}
        if not config.get("reidentify_description_scan", False):
            return names, content

        fields = self._get_effective_setting(
            data, branch_schema_class, "identity_fields"
        ) or list(DESCRIPTION_SCAN_DEFAULT_FIELDS)
        if isinstance(fields, str):
            fields = [fields]
        for key, score in _description_candidates(data, entry_name, fields):
            if key not in names:
                names.append(key)
            content[key] = score
        return names, content

    def _reidentify_check(
        self,
        branch_name: str,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        formatted_data,
        keys: list,
        entry_name: str,
    ) -> str | None:
        """Arbitrate one proposed entry name against existing entries.

        Returns the canonical name the entity should be keyed under when the gate
        merges (the merge is applied here), or None when the name should be minted
        normally — no candidate, a negative verdict, or a configuration that
        cannot carry the cross-subject pointer rewrite.
        """
        candidates, content_scores = self._reidentify_candidate_set(
            data, branch_schema_class, entry_name
        )
        if not candidates:
            return None

        # The pointer rewrite mutates other subjects' live dicts, which the serial
        # loop persists. Under parallel workers those dicts are private snapshots,
        # so a merge would rekey one entry and silently leave every pointer behind.
        workers = int((getattr(self.summarizer, "config", None) or {}).get("max_subject_workers", 1) or 1)
        if workers > 1:
            log.info(
                f"{_GRAY}reidentify: '{entry_name}' looks like '{candidates[0]}' but max_subject_workers={workers}; "
                f"skipping (run serially to merge).{_RESET}"
            )
            return None

        query_template = self._get_effective_setting(data, branch_schema_class, "reidentify_query_prompt_template")
        if not query_template:
            return None

        for candidate in candidates:
            candidate_entry = data.get(candidate, {})
            gate_note = content_scores.get(candidate)
            if gate_note is not None:
                log.info(
                    f"{_GRAY}reidentify: '{entry_name}' content-overlaps '{candidate}' "
                    f"(score {gate_note:.3f}, description scan){_RESET}"
                )
            prompt = self._prompts._create_update_prompt(
                item_name=branch_name,
                field_name="",
                formatted_data=formatted_data,
                prompt_template_str=query_template,
                target_schema_or_type=branch_schema_class,
                entry_name=entry_name,
                candidate=candidate,
                candidate_data=self._brief_entry_view(candidate_entry),
                keys=keys,
            )
            response, _stop = self.summarizer.generate_using_tgwui(
                prompt=prompt,
                state=self.custom_state or {},
                history_path=self.history_path,
                stopping_strings=["NO"],
                match_prefix_only=True,
                phase_id=str(branch_name).lower().replace(" ", "_"),
                step_id="reidentify",
            )
            try:
                check_stop()
            except StopRequested:
                return None
            canonical = _canonical_name_from(strip_response(response))
            if not canonical or _is_negative_verdict(canonical):
                continue

            self._apply_reidentify(branch_name, data, branch_schema_class, formatted_data, keys, candidate, canonical, entry_name)
            return canonical
        return None

    def _rewrite_references(self, old_key: str, canonical: str, formatted_data=None) -> int:
        """Point every reference to `old_key` at `canonical`; returns the count rewritten."""
        rewritten = 0
        for store_name, store in (self.all_subjects_data or {}).items():
            if isinstance(store, dict):
                rewritten += _rewrite_entity_references(store, old_key, canonical)
        if getattr(formatted_data, "data", None) is not None:
            rewritten += _rewrite_entity_references(formatted_data.data, old_key, canonical)
        return rewritten

    def _fold_entry_into(self, data: dict, target_key: str, loser_key: str, alias_field: str) -> bool:
        """Merge the entry at `loser_key` into `target_key` and delete the loser key.

        Union the aliases, keep the higher importance, keep non-empty fields from
        either side, and drop the duplicate so both names resolve to one entry.
        """
        if loser_key == target_key or loser_key not in data:
            return False
        target = data.get(target_key)
        loser = data.get(loser_key)
        if not isinstance(target, dict):
            return False
        if isinstance(loser, dict):
            for k, v in loser.items():
                if k == alias_field:
                    continue
                if k not in target or target[k] in (None, "", [], {}):
                    target[k] = v
                elif k == "importance" and isinstance(target[k], dict) and isinstance(v, dict):
                    if (v.get("score") or 0) > (target[k].get("score") or 0):
                        target[k] = v
                elif isinstance(target[k], dict) and isinstance(v, dict):
                    for kk, vv in v.items():
                        target[k].setdefault(kk, vv)
            aliases = target.setdefault(alias_field, [])
            if isinstance(aliases, list):
                for name in [loser_key, *(loser.get(alias_field) or [])]:
                    if isinstance(name, str) and name and name not in aliases:
                        aliases.append(name)
                aliases[:] = [a for a in aliases if a != target_key]
        data.pop(loser_key, None)
        return True

    def _apply_reidentify(
        self,
        branch_name: str,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        formatted_data,
        keys: list,
        old_key: str,
        canonical: str,
        proposed: str,
    ) -> None:
        """Execute the merge: canonical key wins, losers become aliases, pointers follow."""
        alias_field = self._get_effective_setting(data, branch_schema_class, "alias_field") or "aliases"

        if canonical == old_key:
            # The existing entry already carries the canonical name; the proposal
            # is just another name for it, so only the alias list grows.
            if proposed in data and proposed != old_key:
                # Both names are entries: fold the duplicate's content in and drop it.
                self._fold_entry_into(data, old_key, proposed, alias_field)
                rewritten = self._rewrite_references(proposed, old_key, formatted_data)
                target = data.get(old_key)
                if isinstance(target, dict):
                    # Re-added after the rewrite: a loser's name is what the alias
                    # list is for, and the rewrite cannot tell an alias from a pointer.
                    aliases = target.setdefault(alias_field, [])
                    if isinstance(aliases, list):
                        if proposed not in aliases:
                            aliases.append(proposed)
                        aliases[:] = [a for a in aliases if a != old_key]
                log.info(
                    f"{_SUCCESS}reidentify: folded '{proposed}' into '{old_key}' in '{branch_name}' "
                    f"({rewritten} reference(s) rewritten).{_RESET}"
                )
                return
            entry = data.get(old_key, {})
            if isinstance(entry, dict):
                aliases = entry.setdefault(alias_field, [])
                if isinstance(aliases, list) and proposed not in aliases:
                    aliases.append(proposed)
            log.info(
                f"{_SUCCESS}reidentify: '{proposed}' merged as an alias of '{old_key}' in '{branch_name}'.{_RESET}"
            )
            return

        entry = data.get(old_key)
        if not isinstance(entry, dict):
            return

        # A taken canonical name would silently overwrite its owner, so fold the
        # entry into the existing canonical instead of minting a numeric variant.
        if canonical in data:
            self._fold_entry_into(data, canonical, old_key, alias_field)
            rewritten = self._rewrite_references(old_key, canonical, formatted_data)
            target = data.get(canonical)
            if isinstance(target, dict):
                aliases = target.setdefault(alias_field, [])
                if isinstance(aliases, list):
                    for name in (old_key, proposed):
                        if name and name != canonical and name not in aliases:
                            aliases.append(name)
                    aliases[:] = [a for a in aliases if a != canonical]
            log.info(
                f"{_SUCCESS}reidentify: folded '{old_key}' into existing '{canonical}' in '{branch_name}' "
                f"({rewritten} reference(s) rewritten).{_RESET}"
            )
            return

        # Order-preserving rekey: the moved entry keeps its position, so the
        # per-branch "most recent entry" ordering used by archival is unaffected.
        items = [(canonical if k == old_key else k, v) for k, v in data.items()]
        data.clear()
        data.update(items)

        rewritten = self._rewrite_references(old_key, canonical, formatted_data)

        log.info(
            f"{_SUCCESS}reidentify: re-keyed '{old_key}' to '{canonical}' in '{branch_name}' "
            f"({rewritten} reference(s) rewritten; losers kept as aliases).{_RESET}"
        )
        # Recorded after the pointer rewrite: a loser's name is exactly what the
        # alias list is for, and the rewrite cannot tell an alias from a pointer.
        aliases = entry.get(alias_field)
        if isinstance(aliases, list):
            for name in (old_key, proposed):
                if name not in aliases:
                    aliases.append(name)
            aliases[:] = [a for a in aliases if a != canonical]
        log.info(f"{_HILITE}reidentify: aliases now {entry.get(alias_field)}{_RESET}")

    def _post_mint_identity_merge(
        self,
        branch_name: str,
        data: dict,
        branch_schema_class: ParsedSchemaClass,
        formatted_data,
        keys: list,
        entry_name: str,
        new_entry_data: dict,
    ) -> str | None:
        """Content gate over a freshly minted entry; returns the surviving key.

        The subset gate runs before generation because name tokens are all that
        exist then. A description exists only afterwards, and it is the only thing
        that bridges two names sharing no tokens ("Old Ash" / "Orrel"): measured,
        the scene narration scores the true pair 0.14 while a sibling pair tops at
        0.36, but the generated descriptions score the true pair rank 1 at 0.61
        with the sibling veto silent. So the content gate belongs here, after the
        write, not in front of it.

        Only the alias-fold direction is accepted. A re-key would invalidate
        pointers other subjects and the frozen prefix already hold, so the merge
        that survives is the new name folding into the established entry.
        """
        config = getattr(self.summarizer, "config", None) or {}
        if not config.get("reidentify_description_scan", False):
            return None
        if not isinstance(data, dict):
            return None

        names, content_scores = self._reidentify_candidate_set(data, branch_schema_class, entry_name)
        candidates = [c for c in names if content_scores.get(c, 0.0) >= POST_MINT_SCAN_FLOOR]
        if not candidates:
            if names and content_scores:
                log.info(
                    f"{_GRAY}content gate: '{entry_name}' scored "
                    f"{max(content_scores.values()):.3f} (< {POST_MINT_SCAN_FLOOR}); minting.{_RESET}"
                )
            return None

        query_template = self._get_effective_setting(data, branch_schema_class, "reidentify_query_prompt_template")
        if not query_template:
            return None

        candidate = candidates[0]
        prompt = self._prompts._create_update_prompt(
            item_name=branch_name,
            field_name="",
            formatted_data=formatted_data,
            prompt_template_str=query_template,
            target_schema_or_type=branch_schema_class,
            entry_name=entry_name,
            candidate=candidate,
            candidate_data=self._brief_entry_view(data.get(candidate, {})),
            keys=keys,
        )
        response, _stop = self.summarizer.generate_using_tgwui(
            prompt=prompt,
            state=self.custom_state or {},
            history_path=self.history_path,
            stopping_strings=["NO"],
            match_prefix_only=True,
            phase_id=str(branch_name).lower().replace(" ", "_"),
            step_id="post_mint_identity",
        )
        try:
            check_stop()
        except StopRequested:
            return None
        canonical = _canonical_name_from(strip_response(response))
        if not canonical or _is_negative_verdict(canonical):
            log.info(
                f"{_GRAY}content gate: '{entry_name}' is not '{candidate}' "
                f"(score {content_scores[candidate]:.3f}); minting.{_RESET}"
            )
            return None
        if canonical != candidate:
            # The model named the new entry as canonical: a re-key of the
            # established entry, which is 3.5's decision, not this gate's.
            log.info(
                f"{_WARNING}content gate: '{entry_name}' proposed as canonical over '{candidate}'; "
                f"keeping the mint (re-key is handled by the rename path).{_RESET}"
            )
            return None

        self._apply_reidentify(branch_name, data, branch_schema_class, formatted_data, keys, candidate, candidate, entry_name)
        expanded = recursive_get(formatted_data.data, keys, default=None) if getattr(formatted_data, "data", None) is not None else None
        for store in (data, expanded):
            if isinstance(store, dict):
                store.pop(entry_name, None)
        dropped = self._new_entry_names.get(branch_name, set())
        dropped.discard(entry_name)
        # The mint was rejected, so it is not a legal referent for later prompts.
        self._turn_new_entries.get(branch_name.split(".")[0], set()).discard(entry_name)
        log.info(
            f"{_SUCCESS}content gate: '{entry_name}' merged into '{candidate}' in '{branch_name}' "
            f"(score {content_scores[candidate]:.3f}); the mint was dropped.{_RESET}"
        )
        return candidate