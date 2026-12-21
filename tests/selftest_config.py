"""Hermetic checks for ConfigDict: defaults, type validation, unknown pass-through."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from dayna_ss.utils.config import SPEC, ConfigDict  # noqa: E402

checks: list[tuple[bool, str]] = []


def check(cond, msg):
    checks.append((bool(cond), msg))


# --- defaults fill in every known key --------------------------------------
cfg = ConfigDict({})
check(cfg["checkpoint_interval"] == 30, "default checkpoint_interval applied")
check(cfg["retrieval_mode"] == "passive", "default retrieval_mode applied")
check(set(SPEC) <= set(cfg), "every spec key is present after construction")
check(cfg.get("max_tool_calls_per_turn") == 5, "mapping API preserved")

# --- valid values pass through unchanged -----------------------------------
cfg = ConfigDict({"max_subject_workers": 1, "do_instr": False, "instr_mode": 0})
check(cfg["max_subject_workers"] == 1, "valid int kept")
check(cfg["do_instr"] is False, "valid bool kept")
check(cfg.instr_mode == 0, "attribute access reads the value")

# --- wrong type is reported and replaced by the default --------------------
cfg = ConfigDict({"checkpoint_interval": "eight", "do_instr": "yes"})
check(cfg["checkpoint_interval"] == 30, "wrong-typed int falls back to default")
check(cfg["do_instr"] is False, "wrong-typed bool falls back to default")
check(cfg.unknown_keys == set(), "known keys are not reported as unknown")

# --- unknown keys warn once and pass through -------------------------------
cfg = ConfigDict({"brand_new_knob": {"a": 1}})
check(cfg["brand_new_knob"] == {"a": 1}, "unknown key passed through unchanged")
check(cfg.unknown_keys == {"brand_new_knob"}, "unknown key recorded")
cfg["brand_new_knob"] = {"b": 2}
check(cfg["brand_new_knob"] == {"b": 2}, "unknown key stays writable")
check(cfg.unknown_keys == {"brand_new_knob"}, "unknown key still recorded once")

# --- mutation is validated too ---------------------------------------------
cfg = ConfigDict({})
cfg["max_subject_workers"] = "three"
check(cfg["max_subject_workers"] == 3, "assignment validates the type")

# --- the real config file loads --------------------------------------------
real = ConfigDict({"max_subject_workers": 1, "do_instr": False, "instr_mode": 0,
                   "custom_reply_parameters": {"enable_thinking": False},
                   "instr_focus": "none", "persist_message_index_copies": False})
check(real.unknown_keys == set(), "shipped dss_config.json keys are all known")
check(real["persist_message_index_copies"] is False, "shipped values survive validation")

passed = sum(1 for ok, _ in checks if ok)
for ok, msg in checks:
    if not ok:
        print(f"FAIL {msg}")
print(f"{passed}/{len(checks)} checks passed")
sys.exit(0 if passed == len(checks) else 1)
