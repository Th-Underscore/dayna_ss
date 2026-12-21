"""Per-turn context passed explicitly to the engine's collaborating objects.

Replaces the mixins' implicit ``self.last`` / ``self.config`` /
``self._phase_manager`` lookups: a collaborator receives one ``TurnContext``
instead of reaching into the owning ``Summarizer``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnContext:
    """The collaborators' view of one turn's mutable engine state."""

    last: Any = None
    config: Any = field(default_factory=dict)
    phase_manager: Any = None

    @property
    def schema_parser(self):
        """Schema parser of the last summarization context, if any."""
        return getattr(self.last, "schema_parser", None)

    @property
    def history_path(self):
        """History directory of the last summarization context, if any."""
        return getattr(self.last, "history_path", None)
