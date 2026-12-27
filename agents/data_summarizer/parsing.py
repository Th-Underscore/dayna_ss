"""Pure parsing/resolution helpers for the data summarizer.

Free functions extracted verbatim from data_summarizer (T4 refactor): entry
name normalization/aliases, path-key resolution, tolerant JSON loading,
negative-verdict detection, new-entry name extraction/filtering.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

try:
    import json_repair
    _HAS_JSON_REPAIR = True
except ImportError:
    _HAS_JSON_REPAIR = False

import jsonc

from ...utils.helpers import _GRAY, _RESET, strip_response
from ...utils.log import log

ADD_NEW_MAX_PER_CALL = 4
ADD_NEW_MIN_CONTAINED_NAME_LEN = 4


def _entries_as_list(entries) -> list:
    """Normalize a schema branch to its canonical list shape.

    The schema declares dict-of-entry branches as ``list[T]``, but legacy
    archive code (check_and_archive_chapter/arc) once wrote dicts keyed by
    title. Read the branch as a list regardless of which shape a run has."""
    if not entries:
        return []
    if isinstance(entries, dict):
        return list(entries.values())
    return list(entries)


def _safe_int(value, default: int = 0) -> int:
    """Coerce a value to an int, tolerating None / strings / other junk.

    ``.get(key, 0)`` only guards a MISSING key — a present-but-null value
    (e.g. a freshly-added arc whose ``ending_chapter`` has not been set)
    still flows through as None and crashes arithmetic downstream."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

# Add-new guards (deterministic, generic across all dict-of-entries branches).
# These stop the LLM from fabricating dozens of near-duplicate micro-entries every
# turn (e.g. the ElementMap explosion that drove the soak's call count): reject
# near-duplicate names against existing state and cap batch + total growth.
# Size gate for the whole-subject context re-statement in per-entry calls
# (_context_restatement, mode "auto"): maps under this many chars keep the full
# boundary re-statement as cheap accentuation insurance; larger maps drop it for
# a compact sibling roster instead (see docs/plans/long_horizon_soak_plan.md section 23).

_LEADING_ARTICLES = ("a ", "an ", "the ")


def _normalize_entry_name(name: Any) -> str:
    """Lowercase + strip to alphanumerics only, for deterministic dedupe.

    Leading articles are dropped: "a silhouette" and "the silhouette" are the
    same presence, and unnamed entities are minted under article-varied
    designations ("a stranger", "the stranger") which otherwise pass dedupe.
    """
    if name is None:
        return ""
    s = str(name).lower().strip()
    for art in _LEADING_ARTICLES:
        if s.startswith(art):
            s = s[len(art):]
            break
    return re.sub(r"[^a-z0-9]", "", s)


def _collect_entry_aliases(entry: Any, out: list[str] | None = None, depth: int = 0) -> list[str]:
    """Collect alias strings from a nested entry structure (schema-agnostic).

    Walks dict/list values looking for ``aliases`` arrays (per-relationship,
    per-group, per-element, etc.) so a key can be resolved by nickname/title
    even though the entry itself has no top-level ``aliases`` field. Bounded
    recursion + list cap for safety.
    """
    if out is None:
        out = []
    if depth > 5 or not isinstance(entry, (dict, list)):
        return out
    if isinstance(entry, dict):
        for k, v in entry.items():
            if k == "aliases" and isinstance(v, list):
                out.extend(a for a in v if isinstance(a, str))
            else:
                _collect_entry_aliases(v, out, depth + 1)
    else:
        for v in entry[:200]:
            _collect_entry_aliases(v, out, depth + 1)
    return out


def _resolve_dict_key(data_dict: dict, key: str) -> str | None:
    """Resolve a single key against a dict: exact, normalized, then alias match.

    Returns the canonical key or None if unresolvable.
    """
    if not isinstance(data_dict, dict) or key is None:
        return None
    if key in data_dict:
        return key
    kn = _normalize_entry_name(key)
    if not kn:
        return None
    for k in data_dict:
        if _normalize_entry_name(k) == kn:
            return k
    for k, v in data_dict.items():
        for alias in _collect_entry_aliases(v):
            if _normalize_entry_name(alias) == kn:
                return k
    return None


def resolve_live_referent(referent: str, live) -> tuple[str | None, list[str]]:
    """Resolve a written relationship key against another subject's live entry keys.

    Exact hit first, then keys equal under `_normalize_entry_name` (case, leading
    articles, punctuation): the model does not reproduce apostrophes, so a key it
    spelled `The Examiners chalk slate` names the live `The Examiner's chalk slate`.
    Returns (canonical key, normalized matches). A canonical key is None when the
    referent names nothing (matches empty) or several live keys (ambiguous).
    """
    if not isinstance(referent, str) or not referent:
        return None, []
    if referent in live:
        return referent, [referent]
    want = _normalize_entry_name(referent)
    if not want:
        return None, []
    hits = [k for k in live if _normalize_entry_name(k) == want]
    if len(hits) == 1:
        return hits[0], hits
    return None, hits


def prune_unresolvable_referents(entry_cls, value, all_subjects_data, turn_new_entries, log_fn=None) -> int:
    """Strip relationship-map keys inside a whole-entry value that name no live entry.

    Layer 4c only sees paths whose terminal is a relationship key, so an entry written
    whole (a branch update on `entries.<name>`, an `add_new` mint, an archived scene)
    carries its relationship maps unchecked — s165 stored 22 dangling of 85 element
    relationships, 32 of 127 scene learned, 3 of 353 character knows. The entry itself
    is still worth keeping, so an unresolvable key is dropped and a punctuation-only
    variant is canonicalized onto the live key instead of rejecting the write.

    Returns the number of keys changed.
    """
    if entry_cls is None or not isinstance(value, dict):
        return 0
    from ...utils.subject_names import dynamic_option_fields, live_referent_keys, referent_targets

    fields = dynamic_option_fields(entry_cls)
    if not fields:
        return 0
    changed = 0
    for field_name, spec in fields.items():
        mapping = value.get(field_name)
        if not isinstance(mapping, dict):
            continue
        targets = referent_targets(spec)
        if not targets:
            continue
        live = live_referent_keys(all_subjects_data, turn_new_entries, targets)
        if not live:
            continue
        for key in list(mapping.keys()):
            if not isinstance(key, str) or key.startswith("_"):
                continue
            canonical, _hits = resolve_live_referent(key, live)
            if canonical == key:
                continue
            if canonical is None:
                mapping.pop(key, None)
                changed += 1
                if log_fn:
                    log_fn(f"dropped dangling {field_name} referent '{key}'")
            else:
                mapping[canonical] = mapping.pop(key)
                changed += 1
                if log_fn:
                    log_fn(f"canonicalized {field_name} referent '{key}' -> '{canonical}'")
    return changed


def _retarget_dict_key(d: dict, key: Any, data: dict) -> None:
    """Retarget a single dangling dict key onto its canonical form, in place.

    A *dangle* is a key the model spelled as a lookalike (``The_Second_Runner``)
    that would otherwise mint a stray sibling / dangling edge, while the same
    referent resolves (via ``_resolve_dict_key``) to a distinct, already-present
    key (``Second Runner``). The write is re-addressed onto the canonical node.
    The move is a guaranteed no-op when no distinct collision exists: a key that
    is already canonical (resolves to itself) or to nothing is left untouched —
    so a legitimate shared/undercover identity (a single canonical key) is never
    rewritten. A same-level dangle-vs-canonical clash merges dict payloads rather
    than clobbering, so existing data at the canonical key survives."""
    if not isinstance(key, str):
        return
    canonical = _resolve_dict_key(data, key)
    if canonical is None or canonical == key or key not in d:
        return
    moved = d.pop(key)
    existing = d.get(canonical)
    if isinstance(existing, dict) and isinstance(moved, dict):
        existing.update(moved)
    elif canonical not in d:
        d[canonical] = moved


def _retarget_value(value: Any, data: dict, depth: int = 0) -> Any:
    """Retarget dangling referent keys/row-keys inside an update *value* (H3).

    The branch-update path already canonicalizes the update's *path* via
    ``_resolve_path_keys``; this is the symmetric pass over the *value*. It walks
    the value structure and retargets only keys (dict keys and top-level keys of
    dict rows) — the structural partner/row references that dangles enter through —
    leaving string items, scalars, and prose untouched. A referent is retargeted
    only when it is a distinct collision (resolves to a DIFFERENT existing key),
    so it is idempotent and a guaranteed no-op where no collision exists. The
    structure is rewritten in place and returned."""
    if depth > 12:
        return value
    if isinstance(value, dict):
        for key in list(value.keys()):
            _retarget_dict_key(value, key, data)
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                _retarget_value(v, data, depth + 1)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                for key in list(item.keys()):
                    _retarget_dict_key(item, key, data)
                for k, v in item.items():
                    if isinstance(v, (dict, list)):
                        _retarget_value(v, data, depth + 1)
    return value


def _resolve_path_keys(data: Any, keys: list) -> list:
    """Canonicalize a key path against the live structure.

    At each dict level a key may be: the exact key, a dot-split fragment of a
    key that itself contains dots (``Mr`` + ``Peters`` for ``Mr. Peters``
    written without [brackets]), a case/punctuation variant, or a known alias
    (nickname/title). Returns a canonical key list ready for recursive_get/set.
    """
    result: list = []
    current = data
    i, n = 0, len(keys)
    while i < n:
        key = keys[i]
        if isinstance(current, dict):
            if key in current:
                result.append(key)
                current = current[key]
                i += 1
                continue
            joined = key
            resolved = None
            j = i
            while j < n - 1:
                j += 1
                joined = joined + "." + keys[j]
                # Match the joined fragment against the real keys (normalized:
                # "Mr.Peters" joins back to "Mr. Peters").
                joined_key = _resolve_dict_key(current, joined)
                if joined_key is not None:
                    resolved = (joined_key, j)
                    break
            if resolved:
                result.append(resolved[0])
                current = current[resolved[0]]
                i = resolved[1] + 1
                continue
            canonical = _resolve_dict_key(current, key)
            if canonical is not None:
                result.append(canonical)
                current = current[canonical]
                i += 1
                continue
            # Spurious list-index in a dict context (LLM treats dict keys as
            # list items, e.g. "group_status.Name.0.field" instead of
            # "group_status.Name.field"). Safe to skip: a legitimate numeric
            # dict key would have been caught by the `key in current` check above.
            if key.isdigit():
                i += 1
                continue
            result.append(key)
            current = current.get(key, {})
            i += 1
        elif isinstance(current, list):
            try:
                idx = int(key)
            except (ValueError, TypeError):
                idx = None
            if idx is not None and -len(current) <= idx < len(current):
                # Keep the index as a string: recursive_get/recursive_set
                # expect numeric list indices in string form and convert them
                # themselves; an int index raises in recursive_set.
                result.append(key if isinstance(key, str) else str(key))
                current = current[idx]
            else:
                result.append(key if isinstance(key, str) else str(key))
                current = {}
            i += 1
        else:
            result.append(key)
            i += 1
    return result


_NEGATIVE_VERDICTS = {
    "NO",
    "NO_UPDATES_REQUIRED",
    "UNCHANGED",
    "N/A",
}


def _is_negative_verdict(text: str) -> bool:
    """True for the no-update markers the prompts demand as valid negatives."""
    t = strip_response(text).strip().upper().rstrip(".:")
    if not t:
        return False
    for marker in _NEGATIVE_VERDICTS:
        if len(marker) >= 5:
            if t.startswith(marker):
                return True
        elif t == marker:
            return True
    return False


def _tolerant_json_loads(text: str):
    """Parse LLM JSON with progressive tolerance.

    Tries strict JSONC first, then json_repair (handles the token-level slips small
    models make: colon-for-comma before a nested value, single quotes, unquoted
    keys, trailing commas). Raises json.JSONDecodeError only if both fail.
    """
    try:
        return jsonc.loads(text)
    except json.JSONDecodeError:
        if _HAS_JSON_REPAIR and text.strip():
            try:
                return json_repair.loads(text)
            except Exception:
                pass
        raise


def _is_schema_echo(data: dict) -> bool:
    """True when the model reproduced the prompt's embedded JSONSchema instead of
    generating entry data.

    The new-entry prompt embeds ``get_relevant_json_schema_definitions`` output,
    which has the shape ``{"main_schema": {"$ref": ...}, "definitions": {...}}``.
    A small-active model can latch onto that block and echo it back — the response
    is *valid* JSON, so it would otherwise be stored as a garbage entry. Legitimate
    entry objects never carry these top-level keys.
    """
    keys = set(data.keys())
    if keys & {"main_schema", "definitions"}:
        return True
    if "schema" in keys:
        return True
    return any(isinstance(v, dict) and "$ref" in v for v in data.values())


def _classify_new_entry_names(new_entry_names: list, data: dict) -> tuple[list, list[dict]]:
    """Deterministically filter proposed new-entry names against existing state.

    Rejects: exact/near-duplicate of an existing key, an existing entry's alias,
    a duplicate of another proposed name, and any proposal beyond
    ADD_NEW_MAX_PER_CALL. Returns (kept, rejected) where each rejected record is
    {'name', 'reason', 'matched'} — the caller turns that into retry feedback so
    the model learns the key already exists instead of silently losing a proposal.
    """
    existing = {}
    for k in data.keys():
        norm_k = _normalize_entry_name(k)
        if norm_k:
            existing.setdefault(norm_k, k)
    existing_aliases = {}
    for k, v in data.items():
        for a in _collect_entry_aliases(v):
            norm_a = _normalize_entry_name(a)
            if norm_a:
                existing_aliases.setdefault(norm_a, k)
    kept = []
    rejected = []
    seen = {}
    for name in new_entry_names:
        norm = _normalize_entry_name(name)
        if not norm:
            continue
        if norm in seen:
            rejected.append({"name": name, "reason": "duplicate_proposal", "matched": seen[norm]})
            continue
        # Near-duplicate of an existing entry: exact match, containment where
        # the shorter name is meaningful (>= MIN_CONTAINED_NAME_LEN chars), or
        # an existing entry's known alias (nickname/title of a live entity).
        match = None
        for ex, orig in existing.items():
            if norm == ex:
                match = (orig, "existing_key")
                break
            if len(ex) >= ADD_NEW_MIN_CONTAINED_NAME_LEN and norm in ex:
                match = (orig, "similar")
                break
            if len(norm) >= ADD_NEW_MIN_CONTAINED_NAME_LEN and ex in norm:
                match = (orig, "similar")
                break
        if match is None and norm in existing_aliases:
            match = (existing_aliases[norm], "existing_alias")
        if match is not None:
            rejected.append({"name": name, "reason": match[1], "matched": match[0]})
            continue
        seen[norm] = name
        kept.append(name)
        if len(kept) >= ADD_NEW_MAX_PER_CALL:
            break
    return kept, rejected


def _filter_new_entry_names(new_entry_names: list, data: dict) -> list:
    """Kept names only — see _classify_new_entry_names for the rejection detail."""
    kept, rejected = _classify_new_entry_names(new_entry_names, data)
    for r in rejected:
        if r["reason"] == "existing_alias":
            log.info(f"{_GRAY}add_new: skipping '{r['name']}' (known alias of an existing entry).{_RESET}")
        else:
            log.info(f"{_GRAY}add_new: skipping '{r['name']}' (near-duplicate of existing entry).{_RESET}")
    return kept


def _new_entry_validation_feedback(rejected: list[dict]) -> str:
    """Retry feedback for names that already exist in the branch."""
    parts = []
    for r in rejected:
        if r["reason"] == "existing_key":
            parts.append(f"'{r['name']}' (matches the existing key '{r['matched']}')")
        elif r["reason"] == "existing_alias":
            parts.append(f"'{r['name']}' (an alias of the existing key '{r['matched']}')")
        elif r["reason"] == "similar":
            parts.append(f"'{r['name']}' (near-duplicate of the existing key '{r['matched']}')")
        else:
            parts.append(f"'{r['name']}' (proposed twice)")
    return (
        "VALIDATION ERROR — these proposed names already exist in this list: "
        + ", ".join(parts) + ".\n"
        "An existing entry must NEVER be minted again. If the name refers to the entity that "
        "already exists, answer a reidentify record for it instead: "
        '{"<the new wording>": {"type": "reidentify", "value": "<the existing key>"}}. '
        "Only answer add_new for a name that is genuinely not in the list above — use a "
        "different name, or answer {} if nothing new is present."
    )


def _name_tokens(name: Any) -> set[str]:
    """Normalized name split into its lowercase tokens."""
    return {t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t}


def _reidentify_candidates(existing_dict: dict, entry_name: str) -> list[str]:
    """Existing keys that a proposed name may be a partial restatement of.

    The deterministic dedupe catches exact matches, alias matches and contiguous
    containment ("Vance" inside "Master Orrel Vance"). It cannot see a
    non-contiguous split of the same name ("Master Vance" against "Master Orrel
    Vance": one shared token, no substring relation), which is how one person
    becomes two entries. The signal is therefore a *token subset* in either
    direction — the measured duplicate shape — which incidentally excludes
    relatives and colleagues who merely share a surname token ("Kira Hakari" vs
    "Soren Hakari": neither side is a subset of the other). Candidates are only a
    proposal; the reidentify gate arbitrates identity with the LLM.
    """
    if not isinstance(existing_dict, dict):
        return []
    proposed = _name_tokens(entry_name)
    if not proposed:
        return []
    candidates = []
    for key in existing_dict:
        if str(key).startswith("_"):
            continue
        existing_tokens = _name_tokens(key)
        if not existing_tokens or existing_tokens == proposed:
            continue
        if not (proposed & existing_tokens):
            continue
        if proposed <= existing_tokens or existing_tokens <= proposed:
            candidates.append(key)
    return candidates[:2]


def _description_candidates(existing_dict: dict, entry_name: str, identity_fields: list[str],
                            max_candidates: int = 1) -> list[tuple[str, float]]:
    """Existing keys whose *content* overlaps a proposed entry's, ranked.

    The token-subset gate needs shared name tokens, so it misses "Old Ash" against
    "Master Orrel Vance" entirely. Descriptions carry the bridge ("an elderly man ... red
    thread at the cuff ... speaks in grunts") even when the names share nothing, which is
    what makes this the candidate source the subset gate cannot produce.

    Ranked by IDF-weighted cosine over the roster's own identity texts, because a bare
    Jaccard reverses the ranking and a fixed threshold does not transfer between rosters
    (measured: the twins score 0.476 on a four-entry roster and 0.544 on a twenty-three).
    Sibling pairs are dropped by `_reciprocal_name_mention`.

    One candidate by default. Every candidate beyond the first costs a gate LLM call, and the
    measured gap between the duplicate and the runner-up is wide (0.60 vs 0.38 on s122, 0.55 vs
    0.24 on s114, stopword-free), so the second slot buys nothing but latency.

    Returns (key, score) pairs. Proposals only — the gate still arbitrates identity.
    """
    if not isinstance(existing_dict, dict):
        return []
    live = {k: v for k, v in existing_dict.items()
            if isinstance(k, str) and not k.startswith("_") and isinstance(v, dict)}
    if len(live) < 2 or entry_name not in live:
        return []

    texts = {k: _identity_text(v, identity_fields) for k, v in live.items()}
    if not any(texts.values()):
        return []
    doc_freq: dict[str, int] = {}
    for text in texts.values():
        for token in set(_identity_tokens(text)):
            doc_freq[token] = doc_freq.get(token, 0) + 1
    n = float(len(live))
    idf = {t: math.log(n / (1 + c)) + 1.0 for t, c in doc_freq.items()}

    def _cosine(a: str, b: str) -> float:
        wa, wb = {}, {}
        for t in _identity_tokens(a):
            wa[t] = wa.get(t, 0) + 1
        for t in _identity_tokens(b):
            wb[t] = wb.get(t, 0) + 1
        if not wa or not wb:
            return 0.0
        w = idf.get
        dot = sum(c * wb.get(t, 0) * w(t, 0.0) ** 2 for t, c in wa.items())
        na = math.sqrt(sum((c * w(t, 0.0)) ** 2 for t, c in wa.items()))
        nb = math.sqrt(sum((c * w(t, 0.0)) ** 2 for t, c in wb.items()))
        return dot / (na * nb) if na and nb else 0.0

    mine = texts[entry_name]
    scored = []
    for key, text in texts.items():
        if key == entry_name or not text:
            continue
        if _reciprocal_name_mention(entry_name, mine, key, text):
            continue
        score = _cosine(mine, text)
        if score > 0.0:
            scored.append((score, key))
    scored.sort(reverse=True)
    return [(key, round(score, 4)) for score, key in scored[:max_candidates]]


def _rewrite_entity_references(node: Any, old_name: str, new_name: str) -> int:
    """Rewrite in place every reference to an entity whose key changed, in any subject.

    References take two shapes: a dict key naming the other entity (group_status,
    relationships, characters, knows) and a list item that is the other entity's
    entire value (an element's events list). Full-string equality leaves
    descriptive prose untouched, and underscore keys are engine-owned so they are
    never treated as entity names. A renamed key keeps its original position, so
    per-branch "most recent entry" ordering is unaffected.
    """
    if not old_name or not new_name or old_name == new_name:
        return 0
    count = 0
    if isinstance(node, dict):
        items = list(node.items())
        renamed = False
        for idx, (key, child) in enumerate(items):
            if isinstance(key, str) and not key.startswith("_") and key == old_name:
                items[idx] = (new_name, child)
                renamed = True
                count += 1
            count += _rewrite_entity_references(child, old_name, new_name)
        if renamed:
            node.clear()
            node.update(items)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            if isinstance(item, str):
                if item == old_name:
                    node[idx] = new_name
                    count += 1
            else:
                count += _rewrite_entity_references(item, old_name, new_name)
    return count


# Prose prefixes that mean "nothing new" rather than a name, for the bare-text
# fallback in _extract_entry_names. Small models occasionally answer the name
# query with a sentence instead of an array; these must not become entries.
_NO_NEW_ENTRY_PREFIXES = (
    "no new", "no more", "no changes", "no entries", "no additional",
    "none", "nothing", "not applicable", "n/a", "no (", "there are no",
    "there is no", "i don't see", "i do not see", "i didn't see", "i did not see",
    "cannot", "can't find", "no need",
)


def _extract_entry_names(response: str) -> list[str]:
    """Leniently extract a list of new-entry names from an add_new query response.

    The discovery templates demand a JSON array of strings, but small models
    without reasoning frequently answer with a bare name, one name per line,
    or bulleted names instead. Tries strict JSON -> json_repair -> quoted
    strings -> bare lines (bullets/brackets/quotes/trailing commas stripped).
    Returns [] when nothing plausible is found — the caller simply defers
    discovery to a later turn (add_new re-runs).
    """
    stripped = strip_response(response).strip()
    if not stripped:
        return []

    try:
        parsed = _tolerant_json_loads(stripped)
        if isinstance(parsed, list) and parsed:
            names = [n.strip() for n in parsed if isinstance(n, str) and n.strip()]
            if names:
                return names
    except json.JSONDecodeError:
        pass

    if _is_negative_verdict(stripped) or stripped.lower().startswith(_NO_NEW_ENTRY_PREFIXES):
        return []

    quoted = re.findall(r'"([^"]+)"', stripped)
    if quoted:
        return [q.strip() for q in quoted if q.strip()]

    names = []
    for line in stripped.splitlines():
        cleaned = line.strip().strip("\"'[](){},.").lstrip("-•*·\t ").strip()
        if not cleaned or len(cleaned) > 120 or not any(c.isalnum() for c in cleaned):
            continue
        low = cleaned.lower()
        if _is_negative_verdict(cleaned) or low.startswith(_NO_NEW_ENTRY_PREFIXES):
            continue
        names.append(cleaned)
    return names[:ADD_NEW_MAX_PER_CALL]


def _extract_entry_records(response: str) -> tuple[dict[str, str], list[str], bool]:
    """Parse an add_new query response into reidentify rekeys and new names.

    Three answer shapes, all unambiguous:
      {"New Name": {"type": "reidentify", "value": "Old Name"}}   typed record
      {"New Name": "Old Name"}                                    shorthand for it
      ["Name 1", "Name 2"]                                        legacy flat array

    Returns (reidentify, add_new, structured) where reidentify maps the name the
    story just used to the existing entry it resolves to, and structured marks
    the typed-record contract being used at all. A malformed record degrades to
    add_new: the deterministic filters and the post-mint identity gate still
    guard that path, while guessing at a broken merge would silently drop a
    being.
    """
    stripped = strip_response(response).strip()
    if not stripped:
        return {}, [], False

    try:
        parsed = _tolerant_json_loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, list):
        return {}, [n.strip() for n in parsed if isinstance(n, str) and n.strip()], False

    if not isinstance(parsed, dict):
        # Not JSON: the lenient name extractor covers bare names, lines, quotes.
        return {}, _extract_entry_names(response), False

    reidentify: dict[str, str] = {}
    add_new: list[str] = []
    for key, value in parsed.items():
        name = key.strip() if isinstance(key, str) else ""
        if not name:
            continue
        if isinstance(value, str):
            target = value.strip()
            if target:
                reidentify[name] = target
            else:
                add_new.append(name)
            continue
            continue
        if isinstance(value, dict):
            kind = str(value.get("type", "")).strip().lower()
            if kind == "reidentify" and isinstance(value.get("value"), str) and value["value"].strip():
                reidentify[name] = value["value"].strip()
                continue
            if kind == "add_new":
                add_new.append(name)
                continue
        add_new.append(name)
    return reidentify, add_new, True

defaults_to_inherit = [
    "gate_check_prompt_template",
    "branch_query_prompt_template",
    "branch_update_prompt_template",
    "update_prompt_template",
]


# Words a descriptive clause is built from, so a clause key carries no name signal. Distinct
# from the token-subset gate above: a clause ("the hooded figure") has no stable name to subset.
_CLAUSE_FILLER = frozenset({
    "the", "a", "an", "of", "in", "at", "with", "who", "figure", "man", "woman", "boy",
    "girl", "person", "presence", "bulk", "hooded", "old", "new", "first", "second", "third",
    "silhouette", "shape", "someone", "thing",
})



def _identity_text(entry: dict, fields: list[str]) -> str:
    """Concatenate an entry's identity fields; dict/list fields contribute their values."""
    if not isinstance(entry, dict):
        return ""
    parts = []
    for field in fields:
        value = entry.get(field)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            parts.extend(str(v) for v in value.values() if isinstance(v, str))
        elif isinstance(value, list):
            parts.extend(str(v) for v in value if isinstance(v, str))
    return " ".join(p for p in parts if p)


def _identity_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-']+", str(text).lower())


def _reciprocal_name_mention(a_key: str, a_text: str, b_key: str, b_text: str) -> bool:
    """True when each entry's identity text names the other — the sibling signature.

    Two distinct people who are closely related name each other in their descriptions,
    because that is what a description of a related person does. Two entries that are one
    being do not: the duplicate's description never invents the other key. Measured on the
    Hakari twins (fires) against Old Ash / Master Orrel Vance (does not), 7 of 7 runs.
    """
    a_names = _name_tokens(a_key) - _CLAUSE_FILLER
    b_names = _name_tokens(b_key) - _CLAUSE_FILLER
    if not a_names or not b_names:
        return False
    return b_names <= set(_identity_tokens(a_text)) and a_names <= set(_identity_tokens(b_text))
