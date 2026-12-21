"""Shared DSS logger.

Every engine message goes through one logger whose formatter emits only the
message text, so the line layout stays byte-identical to the former ``print``
calls and the run-log parsers (``benchmarks/deep_timing.py``,
``soak_dashboard.py``, ``analyze_run.py``) keep matching unchanged.
"""

from __future__ import annotations

import logging
import sys

LOGGER_NAME = "dss"


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Return the DSS logger, attaching the message-only stderr handler once."""
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "_dss_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._dss_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


log = configure_logging()
