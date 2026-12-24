"""Per-turn state shared by the DataSummarizer collaborators.

``DataSummarizer`` owns one ``DataTurn`` per turn and constructs its
collaborators (prompts, discovery, updates, traversal, reidentify) with it
plus the peers they call, instead of inheriting their methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DataTurn:
    """Everything one summarization pass is about."""

    summarizer: Any
    exchange: tuple[str, str]
    custom_state: dict
    history_path: Any
    schema_parser: Any
    all_subjects_data: dict
    phase_manager: Any
    real_history: list | None = None
    # Entry-selection whitelists (map branch_name -> set of entry keys that
    # must be updated this pass). None/absent = run all.
    entry_whitelists: dict[str, set[str] | None] = field(default_factory=dict)
    # Names added by add_new this pass, per map branch_name.
    new_entry_names: dict[str, set[str]] = field(default_factory=dict)
    # Names minted so far this turn, across subjects, keyed by subject root.
    turn_new_entries: dict[str, set[str]] = field(default_factory=dict)
    # Snapshot of _{unit}_number fields at turn start, used to detect which
    # units were archived this turn.
    turn_start_numbers: dict[str, int] = field(default_factory=dict)

    @property
    def user_input(self) -> str:
        return self.exchange[0]

    @property
    def output(self) -> str:
        return self.exchange[1]


class TurnCollaborator:
    """Base class for the DataSummarizer collaborators: proxies ``turn`` state."""

    def __init__(self, turn: DataTurn):
        self.turn = turn

    @property
    def summarizer(self):
        return self.turn.summarizer

    @property
    def user_input(self):
        return self.turn.user_input

    @property
    def output(self):
        return self.turn.output

    @property
    def custom_state(self):
        return self.turn.custom_state

    @property
    def history_path(self):
        return self.turn.history_path

    @property
    def schema_parser(self):
        return self.turn.schema_parser

    @property
    def all_subjects_data(self):
        return self.turn.all_subjects_data

    @property
    def real_history(self):
        return self.turn.real_history

    @property
    def _phase_manager(self):
        return self.turn.phase_manager

    @property
    def _entry_whitelists(self):
        return self.turn.entry_whitelists

    @property
    def _new_entry_names(self):
        return self.turn.new_entry_names

    @property
    def _turn_new_entries(self):
        return self.turn.turn_new_entries

    @property
    def _turn_start_numbers(self):
        return self.turn.turn_start_numbers
