"""Phase/step reporting helpers for the UI phase manager.

The engine reports progress with paired calls (``start_step``/``done_step``,
``start_phase``/``done_phase``) around each unit of work. These context
managers keep the pair together so an exception can never leave a step open.
"""

from __future__ import annotations

import contextlib


@contextlib.contextmanager
def phase_step(pm, phase_id: str, step_id: str, message: str | None = None,
               data: dict | None = None, *, done_message: str | None = None):
    """Report one step: start on entry, done on success, warn + error on exception."""
    if pm is None:
        yield
        return
    pm.start_step(phase_id, step_id, message, data)
    try:
        yield
    except Exception as exc:
        pm.warn_step(phase_id, step_id, f"{type(exc).__name__}: {exc}")
        pm.error_phase(phase_id, str(exc))
        raise
    else:
        pm.done_step(phase_id, step_id, done_message)


@contextlib.contextmanager
def phase(pm, phase_id: str, name: str | None = None):
    """Report one phase: start on entry, done on success, error on exception."""
    if pm is None:
        yield
        return
    pm.start_phase(phase_id, name)
    try:
        yield
    except Exception as exc:
        pm.error_phase(phase_id, str(exc), name)
        raise
    else:
        pm.done_phase(phase_id, name)
