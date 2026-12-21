"""Per-turn storage of subject state.

One chat's history is a directory of turn directories, each named by a hash of
the conversation up to that turn and holding one `<subject>.json` per schema
subject (or a `delta.json` once pruned). This module owns that layout: resolving
a turn path, loading and saving subject files, the delta commit/prune cycle and
the first-scene population marker.
"""

import hashlib
from pathlib import Path
from typing import Iterable

from .helpers import load_json, save_json
from . import history_delta as hd

FIRST_SCENE_MARKER = ".populated_from_first_scene"


def turn_hash(history) -> str:
    """The directory name for a conversation prefix."""
    return hashlib.sha1(str(history).encode("utf-8")).hexdigest()[:24]


class TurnStore:
    """The history directories of one chat."""

    def __init__(self, chat_dir: Path):
        self.chat_dir = Path(chat_dir)

    @classmethod
    def for_turn(cls, turn_dir: Path) -> "TurnStore":
        return cls(Path(turn_dir).parent)

    def turn_dir(self, history) -> Path:
        return self.chat_dir / turn_hash(history)

    # --- subject files ---

    def load_subjects(self, turn_dir: Path, subject_names: Iterable[str]) -> dict[str, dict]:
        turn_dir = Path(turn_dir)
        return {name: load_json(turn_dir / f"{name}.json") or {} for name in subject_names}

    def save_subjects(self, turn_dir: Path, subjects: dict[str, dict]) -> None:
        turn_dir = Path(turn_dir)
        for name, data in subjects.items():
            if not save_json(data, turn_dir / f"{name}.json"):
                raise OSError(f"Could not save {name}.json to {turn_dir}")

    # --- delta history ---

    def materialize(self, turn_dir: Path) -> None:
        hd.materialize(turn_dir)

    def unseal(self, turn_dir: Path) -> Path | None:
        return hd.unseal(turn_dir)

    def commit(self, turn_dir: Path, parent_dir: Path, checkpoint_interval: int) -> None:
        hd.commit(turn_dir, parent_dir, checkpoint_interval)

    def prune(self, keep: Path) -> None:
        hd.prune(keep)

    def load_state(self, turn_dir: Path) -> dict[str, dict]:
        return hd.load_state(turn_dir)

    def has_state(self, turn_dir: Path) -> bool:
        return hd.has_state(turn_dir)

    def seed_from_ancestor(self, history, turn_dir: Path) -> Path | None:
        """Fill an empty turn dir from the longest prefix of `history` that has a saved turn."""
        turn_dir = Path(turn_dir)
        if self.has_state(turn_dir):
            return None
        for k in range(len(history) - 1, 0, -1):
            ancestor = self.turn_dir(history[:k])
            if ancestor != turn_dir and self.has_state(ancestor):
                self.save_subjects(turn_dir, self.load_state(ancestor))
                return ancestor
        return None

    # --- first-scene population marker ---

    @staticmethod
    def is_populated(*turn_dirs: Path) -> bool:
        return any((Path(d) / FIRST_SCENE_MARKER).exists() for d in turn_dirs if d)

    @staticmethod
    def mark_populated(*turn_dirs: Path) -> None:
        for d in turn_dirs:
            if d:
                (Path(d) / FIRST_SCENE_MARKER).write_text("")
