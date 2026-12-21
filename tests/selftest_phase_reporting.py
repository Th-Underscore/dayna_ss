"""Hermetic checks for the phase reporting context managers and check_stop."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.runtime import StopRequested, check_stop, runtime  # noqa: E402
from dayna_ss.utils.phase_reporting import phase, phase_step  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


class _PM:
    def __init__(self):
        self.calls = []

    def start_step(self, phase_id, step_id, message=None, data=None):
        self.calls.append(("start_step", phase_id, step_id, message))

    def done_step(self, phase_id, step_id, message=None, data=None):
        self.calls.append(("done_step", phase_id, step_id, message))

    def warn_step(self, phase_id, step_id, message, data=None):
        self.calls.append(("warn_step", phase_id, step_id, message))

    def start_phase(self, phase_id, name=None):
        self.calls.append(("start_phase", phase_id, name))

    def done_phase(self, phase_id, name=None):
        self.calls.append(("done_phase", phase_id, name))

    def error_phase(self, phase_id, error, name=None):
        self.calls.append(("error_phase", phase_id, error))


# --- phase_step: happy path pairs start/done, no warn/error -----------------
pm = _PM()
with phase_step(pm, "p", "s", "doing it", {"k": 1}, done_message="did it"):
    pass
check([c[0] for c in pm.calls] == ["start_step", "done_step"], "phase_step pairs start and done")
check(pm.calls[0][3] == "doing it" and pm.calls[1][3] == "did it", "phase_step forwards the messages")

# --- phase_step: exception warns the step, errors the phase, re-raises ------
pm = _PM()
try:
    with phase_step(pm, "p", "s", "doing it"):
        raise ValueError("boom")
    raised = False
except ValueError:
    raised = True
check(raised, "phase_step re-raises the exception")
kinds = [c[0] for c in pm.calls]
check(kinds == ["start_step", "warn_step", "error_phase"], "phase_step warns then errors on failure")
check("boom" in pm.calls[-1][2], "error_phase carries the exception text")

# --- phase_step: None phase manager is a no-op -----------------------------
with phase_step(None, "p", "s", "msg"):
    pass
check(True, "phase_step tolerates a missing phase manager")

# --- phase: pairs start/done, errors on exception ---------------------------
pm = _PM()
with phase(pm, "instr", "Instruction Generation"):
    pass
check([c[0] for c in pm.calls] == ["start_phase", "done_phase"], "phase pairs start and done")

pm = _PM()
try:
    with phase(pm, "instr"):
        raise RuntimeError("nope")
except RuntimeError:
    pass
check([c[0] for c in pm.calls] == ["start_phase", "error_phase"], "phase errors on exception")

with phase(None, "instr"):
    pass
check(True, "phase tolerates a missing phase manager")

# --- check_stop / StopRequested --------------------------------------------
runtime.configure(stop_provider=lambda: False)
check_stop()
check(True, "check_stop is a no-op when the stop flag is clear")

runtime.configure(stop_provider=lambda: True)
try:
    check_stop()
    raised = False
except StopRequested:
    raised = True
check(raised, "check_stop raises StopRequested when the stop flag is set")

runtime.configure(stop_provider=lambda: False)

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
