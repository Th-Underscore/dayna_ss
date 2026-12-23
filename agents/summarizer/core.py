"""Summarizer engine core (T4 extraction).

Summarizer composes the extracted mixins (LLM client, instruction generator;
context engine and population follow) and retains orchestration:
summarization turn phases, subject processing, scene-transition bookkeeping,
chunk saving, and the shared support classes below.
"""
from typing import Any, Callable, TextIO
from os import PathLike
import copy
import re
import threading
import traceback
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from ...runtime import runtime, check_stop, StopRequested

# from ...utils.memory_management import VRAMManager
from ...ui import get_update_queue, PhaseManager
from ...rag.structured_rag.context_retriever import (
    RetrievalContext,
    StoryContextRetriever,
)

from ...utils.config import ConfigDict
from ...utils.turn_store import TurnStore
from ...utils.helpers import (
    _ERROR,
    _SUCCESS,
    _HILITE,
    _BOLD,
    _WARNING,
    _RESET,
    _DEBUG,
    History,
    load_json,
    save_json,
    strip_thinking,
)

from ...utils.schema_parser import SchemaParser, ParsedSchemaClass, Trigger, Action
from ...utils.phase_reporting import phase, phase_step
from ...utils.subject_names import SUBJECTS

from ...tools.definitions.dynamic_tools import create_dss_tool_executors, create_dss_tool_definitions
from ...tools.tool_registry import Tool, ToolRegistry


# Instruction-block engine (repetition guard, rings, context blocks) lives in
# ./instruction_blocks.py (T3 extraction; pure functions).


class DualStream:
    def __init__(self, primary: TextIO, secondary: TextIO):
        self.primary = primary
        self.secondary = secondary

    def write(self, data):
        self.primary.write(data)
        self.secondary.write(data)

    def flush(self):
        self.primary.flush()
        self.secondary.flush()


@dataclass
class SummarizationContextCache:
    history_path: Path
    state: dict
    custom_state: dict
    context: tuple[RetrievalContext, StoryContextRetriever, int, str]
    original_seed: int
    schema_parser: SchemaParser
    history_length: int | None = None
    is_new_scene_turn: bool = False
    is_new_scene_auto_detected: bool = False
    new_scene_start_node: int | None = None
    detected_new_entities: list | None = None
    force_next_chapter: bool = False
    force_next_arc: bool = False



class _LockedPhaseManager:
    """One shared PhaseManager with every mutating call serialized under one RLock.

    The DataSummarizer subject loop can run concurrently (max_subject_workers > 1).
    PhaseManager is not thread-safe (single-slot _active_phase/_active_step, unlocked
    step appends), so all mutations go through this wrapper. The UI still shows every
    subject phase independently because the update queue tracks phases by id.
    """

    _MUTATING = {
        "start_phase", "done_phase", "error_phase", "skip_phase",
        "start_step", "update_step", "warn_step", "done_step",
        "start_turn", "end_turn", "end_session", "separator",
    }

    def __init__(self, pm: PhaseManager):
        self._pm = pm
        self._lock = threading.RLock()

    def _locked(self, name):
        def wrapper(*args, **kwargs):
            with self._lock:
                return getattr(self._pm, name)(*args, **kwargs)
        return wrapper

    def __getattr__(self, name):
        if name in self._MUTATING:
            return self._locked(name)
        return getattr(self._pm, name)


def _build_worker_all_subjects(all_subjects_data: dict, subject_name: str) -> dict:
    """Frozen snapshot of OTHER subjects; this subject's dict stays LIVE.

    The worker mutates only its own subject's dict in place, so the original
    all_subjects_data (also the main DataSummarizer's) reflects every subject's final
    state after the barrier — post-loop chapter/arc checks need no merging, and the
    worker's own reads match serial exactly. Copying the other subjects removes the
    concurrent dict-mutation/iteration crash risk.
    """
    snap = copy.deepcopy(all_subjects_data)
    snap[subject_name] = all_subjects_data[subject_name]
    return snap


from .llm_client import LLMClient
from .instruction_generator import InstructionGenerator
from .context_engine import ContextEngine, base_state  # noqa: F401 (re-export)
from .population import Population
from ..formatted_data import FormattedData, MessageSummarizer  # noqa: F401 (re-export)
from ...utils.log import log


class Summarizer:
    def __init__(self, config_path: PathLike | None = None, phase_manager: PhaseManager | None = None):
        """
        Create a Summarizer and initialize its configuration, tool registry, and UI integration.

        If `config_path` is provided, load configuration from that path; otherwise load the default
        `dss_config.json` from the extension root. Initializes internal state used by the summarizer:
        - `self.last` (context cache),
        - tool executors and the tool registry,
        - real-time UI update queue and phase manager.

        Parameters:
            config_path (PathLike | None): Path to a JSON configuration file. When `None`, the
                default configuration at the extension root (`runtime.extension_dir / "dss_config.json"`)
                is loaded.
        """
        dss_dir = runtime.extension_dir  # Root directory of the extension
        self.config = self._load_config(config_path or dss_dir / "dss_config.json")

        # self.vram_manager = VRAMManager()
        # # Initialize RAG system
        # self.story_rag = StoryRAG(
        #     collection_prefix="story_summary",
        #     persist_directory=EXTENSION_DIR / "storage" / "vectors"
        # )
        self.last: SummarizationContextCache | None = None
        # Cross-turn instruction state (previous block + recent-imagery ring)
        # lives on the InstructionGenerator collaborator, which outlives a turn.
        # Last successfully-saved non-empty subject state, keyed by chat directory then
        # subject name. Load-time fallback so a wiped/missing subject file (an update
        # exception or crashed write) can never silently empty a subject for every later
        # turn. Scoped per chat: the summarizer outlives a chat, so an unscoped map would
        # restore one chat's data into another.
        self._last_good_subjects: dict[str, dict[str, dict]] = {}
        self.dss_tool_executors: dict[str, Callable] = {}
        self.tool_registry = ToolRegistry()
        self._init_tool_registry()

        # Real-time UI update system
        self._update_queue = get_update_queue()
        self._phase_manager = phase_manager or PhaseManager(queue=self._update_queue)
        self.llm = LLMClient(
            config=self.config,
            update_queue=self._update_queue,
            tool_registry=self.tool_registry,
            log_activity=self.log_activity,
            hash_key=self.hash_key,
        )

    def _init_tool_registry(self) -> None:
        """Initialize DSS tool executors for TGWUI's native tool system."""
        self.dss_tool_executors = create_dss_tool_executors(self)
        runtime.register_tool_executors(self.dss_tool_executors)

        tool_defs = create_dss_tool_definitions()
        for tool_def in tool_defs:
            func_def = tool_def.get("function", {})
            tool = Tool(
                name=func_def.get("name", ""),
                description=func_def.get("description", ""),
                parameters=[],
                handler=self.dss_tool_executors.get(func_def.get("name")),
            )
            self.tool_registry.register(tool)

        self.tool_registry.set_callbacks(
            on_tool_call=self._on_tool_call,
            on_tool_result=self._on_tool_result,
        )

        log.info(f"{_SUCCESS}Initialized DSS tool executors: {list(self.dss_tool_executors.keys())}{_RESET}")

    def _on_tool_call(self, tool_name: str, arguments: dict) -> None:
        """Callback when a tool is called."""
        self.log_activity("Tool Call", f"{tool_name}({arguments})", "info")
        log.info(f"{_DEBUG}Tool call: {tool_name} with args {arguments}{_RESET}")

    def _on_tool_result(self, tool_name: str, result: Any, error: str | None) -> None:
        """Callback when a tool result is ready."""
        if error:
            self.log_activity("Tool Error", f"{tool_name}: {error}", "error")
            log.error(f"{_ERROR}Tool error: {tool_name}: {error}{_RESET}")
        else:
            result_preview = str(result)[:100] + "..." if len(str(result)) > 100 else str(result)
            self.log_activity("Tool Result", f"{tool_name}: {result_preview}", "success")
            log.info(f"{_DEBUG}Tool result: {tool_name}: {result_preview}{_RESET}")

    # --- Context engine (delegated to the ContextEngine collaborator) ---

    @property
    def last(self):
        return self._ctx().last

    @last.setter
    def last(self, value):
        self._ctx().last = value


    def _ctx(self) -> ContextEngine:
        obj = self.__dict__.get("_ctx_collab")
        if obj is None:
            obj = ContextEngine(
                config=getattr(self, "config", None) or {},
                format_dialogue=lambda *a, **k: self.format_dialogue(*a, **k),
                format_number=lambda *a, **k: self.format_number(*a, **k),
                generate_with_sse=lambda *a, **k: self.generate_with_sse(*a, **k),
                populate_subject_direct=lambda *a, **k: self._populate_subject_direct(*a, **k),
            )
            self.__dict__["_ctx_collab"] = obj
        return obj

    def prepare_context(self, *args, **kwargs):
        return self._ctx().prepare_context(*args, **kwargs)

    def retrieve_and_format_context(self, *args, **kwargs):
        return self._ctx().retrieve_and_format_context(*args, **kwargs)

    def get_retrieval_context(self, *args, **kwargs):
        return self._ctx().get_retrieval_context(*args, **kwargs)

    def retrieve_history_path(self, *args, **kwargs):
        return self._ctx().retrieve_history_path(*args, **kwargs)

    def hash_key(self, *args, **kwargs):
        return self._ctx().hash_key(*args, **kwargs)

    def _check_scene_transition(self, *args, **kwargs):
        return self._ctx()._check_scene_transition(*args, **kwargs)

    def get_current_scene(self, *args, **kwargs):
        return self._ctx().get_current_scene(*args, **kwargs)

    def _consume_forced_unit_boundaries(self, *args, **kwargs):
        return self._ctx()._consume_forced_unit_boundaries(*args, **kwargs)

    def _render_context_order(self, *args, **kwargs):
        return self._ctx()._render_context_order(*args, **kwargs)

    def _assemble_history(self, *args, **kwargs):
        return self._ctx()._assemble_history(*args, **kwargs)

    def _format_general_info_static(self, *args, **kwargs):
        return self._ctx()._format_general_info_static(*args, **kwargs)

    def _recent_dialogue_blocks(self, *args, **kwargs):
        return self._ctx()._recent_dialogue_blocks(*args, **kwargs)

    def _collect_scene_boundaries(self, *args, **kwargs):
        return self._ctx()._collect_scene_boundaries(*args, **kwargs)

    def _rolling_summary_window(self, *args, **kwargs):
        return self._ctx()._rolling_summary_window(*args, **kwargs)

    def _load_summary_nodes(self, *args, **kwargs):
        return self._ctx()._load_summary_nodes(*args, **kwargs)

    def _format_rolling_summaries(self, *args, **kwargs):
        return self._ctx()._format_rolling_summaries(*args, **kwargs)

    def _scene_dialogue_window(self, *args, **kwargs):
        return self._ctx()._scene_dialogue_window(*args, **kwargs)

    def _current_scene_key(self, *args, **kwargs):
        return self._ctx()._current_scene_key(*args, **kwargs)

    # --- Population (delegated to the Population collaborator) ---

    def _pop(self) -> Population:
        obj = self.__dict__.get("_pop_collab")
        if obj is None:
            obj = Population(
                config=getattr(self, "config", None) or {},
                phase_manager=getattr(self, "_phase_manager", None),
                generate_with_sse=lambda *a, **k: self.generate_with_sse(*a, **k),
                get_last=lambda: getattr(self, "last", None),
            )
            self.__dict__["_pop_collab"] = obj
        return obj

    def _populate_from_first_scene(self, *args, **kwargs):
        return self._pop()._populate_from_first_scene(*args, **kwargs)

    def _populate_subject_direct(self, *args, **kwargs):
        return self._pop()._populate_subject_direct(*args, **kwargs)

    def _populate_from_schema(self, *args, **kwargs):
        return self._pop()._populate_from_schema(*args, **kwargs)

    def _set_internal_fields(self, *args, **kwargs):
        return self._pop()._set_internal_fields(*args, **kwargs)

    # --- Instruction generation (delegated to the InstructionGenerator collaborator) ---

    def _instr(self) -> InstructionGenerator:
        obj = self.__dict__.get("_instr_collab")
        if obj is None:
            obj = InstructionGenerator(
                config=getattr(self, "config", None) or {},
                phase_manager=getattr(self, "_phase_manager", None),
                log_activity=getattr(self, "log_activity", lambda *a, **k: None),
                generate_with_sse=lambda *a, **k: self.generate_with_sse(*a, **k),
                prepare_context=lambda *a, **k: self.prepare_context(*a, **k),
                get_last=lambda: getattr(self, "last", None),
            )
            self.__dict__["_instr_collab"] = obj
        return obj

    def generate_instr_prompt(self, *args, **kwargs):
        return self._instr().generate_instr_prompt(*args, **kwargs)

    def _build_instr_generation_prompt(self, *args, **kwargs):
        return self._instr()._build_instr_generation_prompt(*args, **kwargs)

    def _build_reply_prompt(self, *args, **kwargs):
        return self._instr()._build_reply_prompt(*args, **kwargs)

    def _clean_generated_instructions(self, *args, **kwargs):
        return self._instr()._clean_generated_instructions(*args, **kwargs)

    def _append_instr_block(self, *args, **kwargs):
        return self._instr()._append_instr_block(*args, **kwargs)

    # --- LLM generation (delegated to the LLMClient collaborator) ---

    def generate_using_tgwui(self, *args, **kwargs):
        return self.llm.generate_using_tgwui(*args, **kwargs)

    def generate_with_sse(self, *args, **kwargs):
        return self.llm.generate_with_sse(*args, **kwargs)

    def generate_summary_with_streaming(self, *args, **kwargs):
        return self.llm.generate_summary_with_streaming(*args, **kwargs)

    def generate_with_tool_loop(self, *args, **kwargs):
        return self.llm.generate_with_tool_loop(*args, **kwargs)

    def execute_tool_result(self, *args, **kwargs):
        return self.llm.execute_tool_result(*args, **kwargs)

    def log_activity(self, event: str, details: str = "", level: str = "info") -> None:
        """Log an activity to the activity logger.

        Args:
            event: Short name of the event
            details: Additional details
            level: Log level - "info", "success", "warning", "error"
        """
        runtime.activity_logger.log(event, details, level)

    def _load_config(self, config_path: PathLike) -> ConfigDict:
        """Load summarizer configuration from a JSON file at `config_path`."""
        return ConfigDict(load_json(config_path) or {}, name=str(config_path))

    @property
    def retrieval_mode(self) -> str:
        """Get current retrieval mode: 'passive' or 'active'."""
        return self.config.get("retrieval_mode", "passive")

    @retrieval_mode.setter
    def retrieval_mode(self, mode: str) -> None:
        """Set retrieval mode."""
        if mode not in ("passive", "active"):
            raise ValueError(f"Invalid retrieval mode: {mode}. Must be 'passive' or 'active'.")
        self.config["retrieval_mode"] = mode
        self.log_activity("Retrieval Mode", f"Switched to {mode} mode", "info")
        log.info(f"{_HILITE}Retrieval mode set to: {mode}{_RESET}")

    def save_message_chunks(self, message: str, index: int, current_timestamp: str, path: Path | None = None, do_determine_speakers: bool = True, exchange: str | None = None) -> None:
        """Save message chunks to the history path with timestamp."""
        log.info(f"{_BOLD}save_message_chunks{_RESET} Path: {path}, Index: {index}, Timestamp: {current_timestamp}")
        if not path:
            if not self.last or not self.last.history_path:
                log.error(f"{_ERROR}History path not set in save_message_chunks{_RESET}")
                raise ValueError("History path not set")
            path = self.last.history_path

        try:
            if not self.last or not self.last.context:
                log.error(f"{_ERROR}Summarizer.last.context not available for MessageChunker init in save_message_chunks.{_RESET}")
                raise RuntimeError("Summarizer.last.context not available for MessageChunker initialization.")

            context_retriever = self.last.context[1]
            if not isinstance(context_retriever, StoryContextRetriever):
                raise TypeError(f"Expected StoryContextRetriever, got {type(context_retriever)}")

            chunker = context_retriever.chunker
            chunks = chunker.process_message(message, index, current_timestamp, do_determine_speakers=do_determine_speakers, exchange=exchange)
            log.info(f"{_SUCCESS}Stored {len(chunks)} message chunks for index {index}{_RESET}")
        except Exception as e:
            log.error(f"{_ERROR}Error processing message chunks for index {index}: {str(e)}{_RESET}")
            traceback.print_exc()

    def update_previous_message_speakers(self, current_message_idx: int, exchange: str | None = None) -> bool:
        """Update speakers for the previous message (current_message_idx - 1) using current state.

        Args:
            current_message_idx: The current message index (e.g., from output). The previous message index
                is calculated as current_message_idx - 1.
            exchange: The latest exchange rendered by the engine, forwarded to the speaker-ID prompt.

        Returns:
            bool: True if update succeeded, False otherwise.
        """
        previous_idx = current_message_idx - 1
        log.info(f"{_BOLD}update_previous_message_speakers{_RESET} Previous index: {previous_idx}")

        try:
            if not self.last or not self.last.context:
                log.error(f"{_ERROR}Summarizer.last.context not available for update_previous_message_speakers.{_RESET}")
                return False

            context_retriever = self.last.context[1]
            if not isinstance(context_retriever, StoryContextRetriever):
                raise TypeError(f"Expected StoryContextRetriever, got {type(context_retriever)}")

            chunker = context_retriever.chunker
            success = chunker.update_message_speakers(previous_idx, exchange)
            if success:
                log.info(f"{_SUCCESS}Updated speakers for previous message index {previous_idx}{_RESET}")
            else:
                log.info(f"{_DEBUG}Could not update speakers for previous message index {previous_idx}.{_RESET}")
            return success
        except Exception as e:
            log.error(f"{_ERROR}Error updating speakers for previous message index {previous_idx}: {str(e)}{_RESET}")
            traceback.print_exc()
            return False

    def _ensure_summarization_phases(self, subject_names: list[str]) -> None:
        """Build the summarization phase list, register unseen phases, and start the turn."""
        pm = self._phase_manager
        summarization_phases = [
            {"id": "context", "name": "Context Preparation", "weight": 1},
        ]
        for subject in subject_names:
            summarization_phases.append({"id": subject.lower().replace(" ", "_"), "name": subject, "weight": 2})
        summarization_phases.extend([
            {"id": "chapter_check", "name": "Chapter Boundary Check", "weight": 1},
            {"id": "arc_check", "name": "Arc Boundary Check", "weight": 1},
            {"id": "message_summary", "name": "Message Summarization", "weight": 1},
            {"id": "chunking", "name": "Message Chunking", "weight": 1},
        ])

        pm.start_turn("Summarization")
        for p in summarization_phases:
            if p["id"] not in pm._phase_lookup:
                phase = {"id": p["id"], "name": p["name"], "weight": p.get("weight", 1)}
                pm._phases.append(phase)
                pm._phase_lookup[p["id"]] = phase
                pm._phase_steps[p["id"]] = []
                pm._total_weight += phase["weight"]


    def _last_good_for(self, history_path: Path) -> dict[str, dict]:
        """The remembered subject states of the chat that `history_path` (a turn dir) belongs to."""
        return self._last_good_subjects.get(str(Path(history_path).parent), {})

    def remember_good_subject(self, history_path: Path, subject: str, data: dict) -> None:
        """Remember a subject's last non-empty state, scoped to its chat."""
        if data:
            self._last_good_subjects.setdefault(str(Path(history_path).parent), {})[subject] = copy.deepcopy(data)

    def _load_all_subjects_data(self, last_history_path: Path, history=None) -> tuple[dict, list[str]]:
        """Load every schema subject's data from disk, restoring wiped files from the last known good state."""
        all_subjects_data = {}
        missing_schemas = []

        # Delta-mode message dirs hold no full subject copies; reconstruct from

        # Step 1: Dynamically load the data for every subject defined in the schema.
        lkg = self._last_good_for(last_history_path)
        store = TurnStore.for_turn(last_history_path)
        names = list(self.last.schema_parser.subjects)
        missing_schemas = [n for n in names if not self.last.schema_parser.get_subject_class(n)]
        all_subjects_data = store.load_subjects(last_history_path, [n for n in names if n not in missing_schemas])
        for subject_name, subject_data in all_subjects_data.items():
            # Wipe guard: if the file is missing/empty but a previous turn
            # saved non-empty data for this subject, restore it instead of
            # letting an empty subject propagate through the copy-forward for
            # the rest of the run (see the t13 characters wipe in
            # cozy_mystery__dded7733: 10 chars -> {} for 15+ turns).
            if not subject_data and lkg.get(subject_name):
                all_subjects_data[subject_name] = copy.deepcopy(lkg[subject_name])
                log.warning(
                    f"{_WARNING}RESTORED {subject_name} from last known good state "
                    f"({len(all_subjects_data[subject_name])} entries) — subject file was missing or empty."
                )
        log.info(f"{_DEBUG}All subjects data: {all_subjects_data.keys()}{_RESET}")
        return all_subjects_data, missing_schemas

    def _auto_detect_scene_transition(self, user_input: str, output: str, history: History, custom_state: dict, all_subjects_data: dict) -> None:
        """Auto-detect a scene transition on non-scene turns (budget split / cooldown floor / LLM check)."""
        pm = self._phase_manager
        if self.last and not self.last.is_new_scene_turn:
            pm.start_phase("scene_detection", "Scene Transition Detection")
            self.log_activity("Scene Detection", "Checking for scene transition...", "info")

            # Scene cadence (Option B): LLM transition check is the primary
            # trigger; turn-count bounds from StoryEvents.defaults provide the
            # cooldown floor and hard cap. Explicit config (in messages) overrides
            # schema; 1 turn = 2 messages.
            se_defaults = {}
            if self.last and self.last.schema_parser:
                _se_def = self.last.schema_parser.definitions.get("StoryEvents")
                if _se_def and hasattr(_se_def, "defaults"):
                    se_defaults = _se_def.defaults
            max_part_msgs = int(self.config.get("max_scene_part_messages", 0) or 0)
            if not max_part_msgs:
                max_part_msgs = int(se_defaults.get("max_turns_before_required", 6)) * 2
            min_part_msgs = int(self.config.get("min_scene_part_messages", 0) or 0)
            if not min_part_msgs:
                min_part_msgs = int(se_defaults.get("suggested_min_turns", 2)) * 2
            cs_data = all_subjects_data.get(SUBJECTS.scene_key()) or {}
            part_start_msg = int(cs_data.get("_scene_start_message") or 0)
            msgs_in_part = (len(history) * 2) - part_start_msg
            if max_part_msgs and msgs_in_part >= max_part_msgs:
                self.last.is_new_scene_turn = True
                self.last.is_new_scene_auto_detected = True
                part_no = int(cs_data.get("_scene_number") or 1)
                self.log_activity(
                    "Scene Detection",
                    f"Budget split: {msgs_in_part} msgs >= {max_part_msgs}; archiving scene part {part_no}",
                    "warning",
                )
                log.info(
                    f"{_DEBUG}Budget scene split: {msgs_in_part} messages in current part "
                    f"(>= {max_part_msgs}); forcing new scene part.{_RESET}"
                )
            elif min_part_msgs and msgs_in_part < min_part_msgs:
                # Cooldown floor: never archive more than once per
                # min_scene_part_messages messages, so a trigger-happy
                # transition check can't fire the heavy on_new_scene pass
                # on back-to-back turns.
                self.log_activity(
                    "Scene Detection",
                    f"Cooldown: {msgs_in_part} msgs < {min_part_msgs}; skipping LLM transition check",
                    "info",
                )
            else:
                # Get recent messages for context (last 4 messages = 2 exchanges)
                recent_history = history[-4:] if len(history) >= 2 else history

                # Ask the LLM if a scene transition occurred
                scene_transition_detected = self._check_scene_transition(
                    user_input, output, recent_history, custom_state
                )

                if scene_transition_detected:
                    self.last.is_new_scene_turn = True
                    self.last.is_new_scene_auto_detected = True
                    self.log_activity("Scene Detection", "Auto-detected new scene transition!", "success")
                    log.info(f"{_DEBUG}Auto-detected scene transition in last exchange(s){_RESET}")
                else:
                    self.log_activity("Scene Detection", "No scene transition detected", "info")

            pm.done_phase("scene_detection")


    def _stamp_new_scene_meta(self, all_subjects_data: dict, history: History) -> None:
        """On a scene turn, advance scene numbering and stamp scene-start/chapter/arc metadata."""
        if self.last and self.last.is_new_scene_turn:
            self._crystallize_scene_state(all_subjects_data)
            if SUBJECTS.scene_key() in all_subjects_data:
                # Track the message index where this scene part begins so the
                # hard message-budget split can count messages per part.
                all_subjects_data[SUBJECTS.scene_key()]["_scene_start_message"] = max(
                    0, (len(history) * 2) - 2
                )

                # Defensive: stamp the new scene's opening message node on
                # start.when so the scene-bounded dialogue window and the
                # rolling-summaries scene-key always resolve, even if the
                # LLM's scene-start rewrite (scene_start_update_prompt_template)
                # answers NO_UPDATES_REQUIRED. Same value as new_scene_start_node
                # computed in prepare_context (history there excludes the current
                # exchange, so len(history[:-1])*2 == len(history)*2 - 2 here).
                _cs_data = all_subjects_data[SUBJECTS.scene_key()]
                _start_key = SUBJECTS.scene_field("start", "start")
                _when_key = SUBJECTS.scene_field("when", "when")
                _start_block = _cs_data.get(_start_key)
                if not isinstance(_start_block, dict):
                    _start_block = {}
                    _cs_data[_start_key] = _start_block
                _start_when = _start_block.get(_when_key)
                if not isinstance(_start_when, dict):
                    _start_when = {}
                    _start_block[_when_key] = _start_when
                _start_when["_message_node"] = f"{max(0, (len(history) * 2) - 2)}_1_1"
                log.info(f"{_DEBUG}Stamped current_scene.start.when._message_node = {_start_when['_message_node']}{_RESET}")

    def _crystallize_scene_state(self, all_subjects_data: dict) -> None:
        """At a scene boundary, promote each Scene* cast entry's crystallize source
        field onto its entity's private target field. One-way copy: the source stays
        in the (outgoing, about-to-be-archived) scene; the target is the entity.
        A cast name resolves to an existing entity entry (normalized) and never
        mints a new one."""
        who = SUBJECTS.scene_who(all_subjects_data.get(SUBJECTS.scene_key()))
        parser = self.last.schema_parser if self.last else None
        if not parser:
            return

        from ..data_summarizer.parsing import _normalize_entry_name

        def _split_path(path: str) -> list[str]:
            parts: list[str] = []
            for seg in path.split("."):
                m = re.match(r'^([^\[]*)((?:\[[^\]]*\])*)$', seg)
                base, brackets = (m.group(1), m.group(2)) if m else (seg, "")
                if base:
                    parts.append(base)
                parts.extend(re.findall(r'\[([^\]]*)\]', brackets))
            return parts

        def _set_parts(root: dict, parts: list[str], value: Any) -> None:
            cur = root
            for part in parts[:-1]:
                cur = cur.setdefault(part, {})
            cur[parts[-1]] = value

        def _entry_key(container: Any, name: str) -> str | None:
            if not isinstance(container, dict):
                return None
            if name in container:
                return name
            wanted = _normalize_entry_name(name)
            if not wanted:
                return None
            return next((k for k in container if _normalize_entry_name(k) == wanted), None)

        for who_key, cast in who.items():
            if not isinstance(cast, list):
                continue
            scene_cls = parser.definitions.get("Scene" + who_key.rstrip("s").capitalize())
            if not scene_cls:
                continue
            for action, cfg in scene_cls.trigger_map.get(Trigger.ON_NEW_SCENE, []):
                if action != Action.CRYSTALLIZE or not cfg:
                    continue
                src, target_tmpl = cfg.get("from"), cfg.get("target")
                if not src or not target_tmpl:
                    continue
                for entry in cast:
                    if not isinstance(entry, dict):
                        continue
                    value, name = entry.get(src), entry.get("name", "")
                    if value is None or not name:
                        continue
                    parts = _split_path(target_tmpl)
                    name_at = next((i for i, p in enumerate(parts) if "{{" in p), -1)
                    if name_at > 0:
                        container: Any = all_subjects_data
                        for seg in parts[:name_at]:
                            container = container.get(seg) if isinstance(container, dict) else None
                        resolved = _entry_key(container, name)
                        if resolved is None:
                            log.warning(
                                f"{_WARNING}Crystallize skipped {who_key} '{name}': no matching entity entry.{_RESET}"
                            )
                            continue
                        name = resolved
                    parts = [p.replace("{{ name }}", name).replace("{{name}}", name) for p in parts]
                    _set_parts(all_subjects_data, parts, value)
                    target = target_tmpl.replace("{{ name }}", name).replace("{{name}}", name)
                    log.info(f"{_DEBUG}Crystallized {who_key} '{name}'.{src} -> {target}{_RESET}")


    def _maybe_populate_first_scene(self, user_input: str, output: str, state: dict, last_history_path: Path, new_history_path: Path, all_subjects_data: dict, has_archived_scenes: bool) -> dict:
        """Run guarded first-scene initial population exactly once per session; returns the (possibly reloaded) subject data."""
        store = TurnStore.for_turn(new_history_path)
        populated_before = (
            store.is_populated(last_history_path, new_history_path)
            or bool((all_subjects_data.get(SUBJECTS.world_info_key()) or {}).get("_populated_from_first_scene"))
        )
        if (
            self.last
            and self.last.is_new_scene_turn
            and not has_archived_scenes
            and not populated_before
        ):
            # Preserve scene/chapter/arc numbers set by the scene turn handler above,
            # since population will reload all_subjects_data from disk.
            if SUBJECTS.scene_key() in all_subjects_data:
                preserved_scene_meta = {
                    k: all_subjects_data[SUBJECTS.scene_key()][k]
                    for k in ("_scene_number", "_chapter_number", "_arc_number", "_scene_start_message")
                    if k in all_subjects_data[SUBJECTS.scene_key()]
                }
            else:
                preserved_scene_meta = {}

            former_parent = store.unseal(last_history_path)
            self._populate_from_first_scene(user_input, output, state, last_history_path)
            try:
                store.mark_populated(last_history_path, new_history_path)
            except Exception as e:
                log.warning(f"{_WARNING}Could not write first-scene marker: {e}{_RESET}")
            all_subjects_data = store.load_subjects(last_history_path, self.last.schema_parser.subjects)
            if preserved_scene_meta and SUBJECTS.scene_key() in all_subjects_data:
                all_subjects_data[SUBJECTS.scene_key()].update(preserved_scene_meta)

            # Initialize the scene-part start marker on the population turn
            # (population creates current_scene without it).
            cs_data = all_subjects_data.get(SUBJECTS.scene_key())
            if cs_data is not None and "_scene_start_message" not in cs_data:
                cs_data["_scene_start_message"] = max(0, (len(state["history"]["internal"]) * 2) - 2)
            # into every subsequent history dir.
            gi_data = all_subjects_data.get(SUBJECTS.world_info_key())
            if gi_data is not None:
                gi_data["_populated_from_first_scene"] = True
                try:
                    save_json(gi_data, last_history_path / f"{SUBJECTS.world_info_key()}.json")
                except Exception as e:
                    log.warning(f"{_WARNING}Could not persist population marker in general_info: {e}{_RESET}")

            if former_parent:
                store.commit(last_history_path, former_parent, self.config["checkpoint_interval"])

        return all_subjects_data

    def _copy_static_session_files(self, last_history_path: Path, new_history_path: Path) -> None:
        """Copy static schema/template files forward to the new history path."""
        save_json(
            load_json(last_history_path / "subjects_schema.json"),
            new_history_path / "subjects_schema.json",
        )
        save_json(
            load_json(last_history_path / "format_templates.json"),
            new_history_path / "format_templates.json",
        )


    def _process_all_subjects(self, data_summarizer, all_subjects_data: dict, custom_state: dict, new_history_path: Path, exchange: tuple[str, str], history: History) -> tuple[dict | None, bool]:
        """Process every subject serially or in parallel; returns (processed_data, stopped)."""
        pm = self._phase_manager
        user_input, output = exchange
        def process_subject_update(subject_name: str, data: dict, schema_class: ParsedSchemaClass) -> dict:
            try:
                check_stop()
            except StopRequested:
                log.info(f"{_HILITE}Stop signal received during subject update for {subject_name}.{_RESET}")
                save_json(data, new_history_path / f"{subject_name}.json")
                return data

            return data_summarizer.generate(subject_name, data, schema_class)  # Triggers are handled by DataSummarizer... probably
            # print(f"{_BOLD}{subject_name}{_RESET} {data_summarizer._should_update_subject(schema_class)}")
            # if data_summarizer._should_update_subject(schema_class):
            #     return data_summarizer.generate(subject_name, data, schema_class)
            # else:
            #     save_json(data, new_history_path / f"{subject_name}.json")
            #     return data

        # Step 2: Dynamically process each subject.
        processed_subjects_data = {}
        total_subjects = len(all_subjects_data)
        max_workers = max(0, int(self.config.get("max_subject_workers", 1)))

        # Build the run list in schema order, skipping missing schemas.
        subjects_to_run = []
        for subject_name, subject_data in all_subjects_data.items():
            schema_class = self.last.schema_parser.get_subject_class(subject_name)
            log.info(f"{_BOLD}Processing subject: {subject_name}{_RESET} {schema_class}")
            if not schema_class:  # Redundant but good for safety
                pm.skip_phase(subject_name.lower().replace(" ", "_"), "Schema not found", subject_name)
                continue
            subjects_to_run.append((subject_name, subject_data, schema_class))

        if max_workers > 1 and len(subjects_to_run) > 1:
            # --- Parallel subject processing ---
            # Each subject is independent (mutates only its own dict, writes only
            # its own {subject}.json), so subjects run concurrently when the backend
            # accepts concurrent requests. NOTE (LMDeploy fork): concurrency 4+
            # segfaults the Turbomind BlockTrie when prefix caching is enabled;
            # keep workers <= 3 with prefix caching, or higher with
            # --disable-prefix-caching.
            locked_pm = _LockedPhaseManager(pm)
            for name, _, _ in subjects_to_run:
                locked_pm.start_phase(name.lower().replace(" ", "_"), name)
            try:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(subjects_to_run))) as pool:
                    futures = {}
                    for name, data, schema in subjects_to_run:
                        futures[pool.submit(
                            self._process_subject_parallel,
                            name, data, schema,
                            _build_worker_all_subjects(all_subjects_data, name),
                            copy.deepcopy(custom_state),
                            new_history_path,
                            (user_input, output),
                            locked_pm,
                            history,
                        )] = name
                    for fut in as_completed(futures):
                        name = futures[fut]
                        processed_subjects_data[name] = fut.result()
                        locked_pm.done_phase(name.lower().replace(" ", "_"), name)
                        self.log_activity("Subject Updated", name, "success")
            except Exception as e:
                for name, _, _ in subjects_to_run:
                    try:
                        pm.error_phase(name.lower().replace(" ", "_"), str(e), name)
                    except Exception:
                        pass
                raise
            # Deterministic key order: schema order, not completion order.
            processed_subjects_data = {
                n: processed_subjects_data[n] for n, _, _ in subjects_to_run
                if n in processed_subjects_data
            }
            try:
                check_stop()
            except StopRequested:
                pm.end_turn()
                pm.end_session(publish=False)
                return processed_subjects_data, True
        else:
            # --- Serial subject processing (original behavior) ---
            for idx, (subject_name, subject_data, schema_class) in enumerate(subjects_to_run, start=1):
                phase_id = subject_name.lower().replace(" ", "_")
                pm.start_phase(phase_id, subject_name)
                log.info(f"{subject_name} exists")

                self.log_activity("Update Subject", f"{subject_name} ({idx}/{total_subjects})", "info")
                try:
                    updated_data = process_subject_update(subject_name, subject_data, schema_class)
                    processed_subjects_data[subject_name] = updated_data
                    pm.done_phase(phase_id, subject_name)
                except Exception as e:
                    pm.error_phase(phase_id, str(e), subject_name)
                    raise

                self.log_activity("Subject Updated", subject_name, "success")

                try:
                    check_stop()
                except StopRequested:
                    pm.end_turn()
                    pm.end_session(publish=False)
                    return processed_subjects_data, True

        return processed_subjects_data, False

    def _update_chunk_scene_event_metadata(self, processed_subjects_data: dict) -> None:
        """Update scene_id/event_id metadata on stored message chunks from processed events data."""
        pm = self._phase_manager
        with phase(pm, "chunking", "Message Chunking"):
            with phase_step(pm, "chunking", "update_metadata", "Updating chunk metadata...",
                            done_message="Metadata updated"):
                if self.last and self.last.context:
                    context_retriever = self.last.context[1]
                    chunker_instance = context_retriever.chunker
                    persist_dir = getattr(chunker_instance, "storage_dir", None) or (context_retriever.history_path / "message_index")
                    events_data = processed_subjects_data.get(SUBJECTS.archive_key(), {})
                    pending_stamps: dict[int, dict] = {}

                    # Stamp chunk metadata from every archival container under events (scenes,
                    # beats, offscreen, chapters). Entry identity is the dict key or the title field —
                    # these entries have no "name" field, so a .get("name") lookup silently matched
                    # nothing and no chunk was ever stamped.
                    for container_name, container in (events_data.items() if isinstance(events_data, dict) else []):
                        if container_name.startswith("_") or not isinstance(container, dict):
                            continue
                        for entry_key, entry_info in container.items():
                            if not isinstance(entry_info, dict):
                                continue
                            entry_id = entry_info.get(SUBJECTS.archive_field("key", "title")) or str(entry_key)
                            start_node = SUBJECTS.range_node(entry_info, "start")
                            end_node = SUBJECTS.range_node(entry_info, "end")
                            if not (start_node and end_node):
                                continue
                            meta_key = "scene_id" if container_name == "scenes" else "event_id"
                            try:
                                start_msg_idx = int(start_node.split("_")[0])
                                end_msg_idx = int(end_node.split("_")[0])
                                # Accumulate, then stamp once: the per-index walk persists the
                                # whole docstore, so re-stamping every archival range on every
                                # turn costs one full write per message in the story.
                                for msg_idx_to_update in range(start_msg_idx, end_msg_idx + 1):
                                    pending_stamps.setdefault(msg_idx_to_update, {})[meta_key] = entry_id
                            except (ValueError, IndexError) as e:
                                log.info(f"{_ERROR}Could not parse message nodes for '{entry_id}': {e}{_RESET}")

                    if pending_stamps and hasattr(chunker_instance, "update_nodes_metadata_bulk"):
                        updated = chunker_instance.update_nodes_metadata_bulk(pending_stamps, persist_dir=persist_dir)
                        log.info(
                            f"{_SUCCESS}Stamped chunk scene/event metadata: {updated} chunk nodes across "
                            f"{len(pending_stamps)} messages{_RESET}"
                        )

                else:
                    log.error(f"{_ERROR}Cannot update scene/event IDs for chunks: Summarizer.last.context not available.{_RESET}")


    def summarize_latest_state(self, output: str, user_input: str, state: dict, history: History) -> str:  # After output
        """
        Summarizes the latest user/assistant exchange into the session's structured subject data and message chunks.

        Prepares retrieval context, runs subject-level summarization and any chapter/arc boundary checks needed for a new scene, generates a concise message summary saved as one or more message chunks, and updates chunk metadata (scene_id and event_id) based on processed events. The method manages PhaseManager phases for each major step and ends the phase session on completion, early stop, or error.

        Parameters:
            output (str): The assistant's text output to be summarized.
            user_input (str): The user's input corresponding to the output.
            state (dict): Current session/generation state used for context and persistence.
            history (History): Conversation history (list-like of exchanges); the last entry is the exchange being summarized.

        Returns:
            str or None: ISO-8601 timestamp string associated with the processed message (derived from scene time when available) on success, or `None` if summarization was aborted or failed.
        """
        log.info(f"{_HILITE}summarize_message{_RESET}")
        self.log_activity("Summarizing", "Processing latest exchange", "info")

        pm = self._phase_manager

        try:
            subject_names = list(self.last.schema_parser.subjects.keys()) if self.last and self.last.schema_parser else []

            self._ensure_summarization_phases(subject_names)

            pm.start_phase("context", "Context Preparation")
            user_input, custom_state_ref = self.prepare_context(user_input, state, history[:-1])
            history[-1][0] = user_input  # TODO: Persist next_scene state for this history_path
            try:
                check_stop()
            except StopRequested:
                log.info(f"{_HILITE}Stop signal received after retrieve_and_format_context in summarize_latest_state.{_RESET}")
                pm.done_phase("context", "Stopped")
                pm.end_turn()
                pm.end_session(publish=False)
                return None

            if not self.last or not self.last.history_path:
                log.error(f"{_ERROR}Summarizer.last.history_path not available after prepare_context{_RESET}")
                pm.done_phase("context", "Missing history path")
                pm.end_turn()
                pm.end_session(publish=False)
                return None
            last_history_path = self.last.history_path
            store = TurnStore.for_turn(last_history_path)
            new_history_path = self.retrieve_history_path(state, history)
            if not new_history_path.exists():
                new_history_path.mkdir(parents=True)
            store.unseal(new_history_path)
            self.backtrack_history(history[:-1], last_history_path)

            from ..data_summarizer import DataSummarizer

            output = strip_thinking(output)

            custom_state = copy.deepcopy(custom_state_ref)
            # offset is the number of complete exchanges BEFORE this one, so the rendered
            # indices match the message indices the chunker stamps -- len(history) counts the
            # current exchange itself and would stamp two too high.
            exchange_text = self.format_dialogue(state, [[user_input, output]], len(history) - 1)
            custom_state["history"]["internal"].append(
                [f"What was the very last exchange?", exchange_text]
            )

            events_data = (
                self.last.context[0].events_full
                if self.last and self.last.context and getattr(self.last.context[0], "events_full", None)
                else (self.last.context[0].subjects.get(SUBJECTS.archive_key(), {}) if self.last and self.last.context else {})
            )
            has_archived_scenes = bool(events_data.get(SUBJECTS.scene_bucket(), {}))

            all_subjects_data, missing_schemas = self._load_all_subjects_data(last_history_path, history)

            if missing_schemas:
                log.error(
                    f"{_ERROR}Could not find required schema definitions for: {missing_schemas}. Aborting summarization.{_RESET}"
                )
                pm.done_phase("context", "Missing schemas")
                pm.end_turn()
                pm.end_session(publish=False)
                return None

            self._auto_detect_scene_transition(user_input, output, history, custom_state, all_subjects_data)

            self._stamp_new_scene_meta(all_subjects_data, history)

            all_subjects_data = self._maybe_populate_first_scene(
                user_input, output, state, last_history_path, new_history_path, all_subjects_data, has_archived_scenes
            )

            data_summarizer = DataSummarizer(
                self, (user_input, output), custom_state, new_history_path, self.last.schema_parser, all_subjects_data, pm,
                real_history=history,
            )

            pm.done_phase("context")

            log.info(f"{_BOLD}Dynamically summarizing data for all subjects using DataSummarizer...{_RESET}")

            self._copy_static_session_files(last_history_path, new_history_path)

            processed_subjects_data, stopped = self._process_all_subjects(
                data_summarizer, all_subjects_data, custom_state, new_history_path, (user_input, output), history
            )
            store.save_subjects(new_history_path, all_subjects_data)
            store.commit(new_history_path, last_history_path, self.config["checkpoint_interval"])
            if stopped:
                return None

            # --- Summarize New Messages ---
            pm.start_phase("message_summary", "Message Summarization")
            pm.start_step("message_summary", "summarize", "Preparing message summary...")
            message_idx = len(history) * 2 - 1  # history was passed as history[:-1] to retrieve_and_format_context

            # Determine current timestamp from the processed current_scene data
            current_timestamp_str = datetime.now().isoformat()
            current_scene_data = processed_subjects_data.get(SUBJECTS.scene_key(), {})
            if current_scene_data:
                scene_time_data = SUBJECTS.scene_when(current_scene_data)
                if scene_time_data.get("specific_time") and scene_time_data.get("date"):
                    current_timestamp_str = f"{scene_time_data['date']}T{scene_time_data['specific_time']}"
                elif scene_time_data.get("date"):
                    current_timestamp_str = scene_time_data["date"]

            self.log_activity("Summarize Messages", f"Message index: {message_idx}", "info")
            msg_summarizer = MessageSummarizer(self, new_history_path, current_timestamp_str)
            msg_summarizer.generate((user_input, output), (message_idx - 1, message_idx))
            try:
                check_stop()
            except StopRequested:
                pm.done_step("message_summary", "summarize", "Stopped")
                pm.done_phase("message_summary", "Stopped")
                pm.end_turn()
                pm.end_session(publish=False)
                return None
            pm.done_step("message_summary", "summarize", "Message chunks saved")
            self.log_activity("Messages Summarized", "Message chunks saved", "success")
            pm.done_phase("message_summary")

            # Production parity: raw sentence/quote-level chunks for verbatim retrieval.
            # script.py stores the user input before generation and the output after
            # summarization; storing both here keeps every driver (soak, tests) on the same
            # path instead of depending on the TGWUI entry point. Speaker determination is
            # deferred for the user message exactly as production does it. Idempotent per
            # message_idx, so the production calls overwrite rather than duplicate.
            self.save_message_chunks(user_input, message_idx - 1, current_timestamp_str, do_determine_speakers=False)
            self.save_message_chunks(output, message_idx, current_timestamp_str, exchange=exchange_text)
            self.update_previous_message_speakers(message_idx, exchange_text)

            self._update_chunk_scene_event_metadata(processed_subjects_data)

            store.prune(new_history_path)
            self.log_activity("Summarization Complete", f"Scene saved at {new_history_path.name}", "success")
            pm.end_session(publish=True)
            return current_timestamp_str

        except Exception as e:
            log.error(f"{_ERROR}Error during summarization or metadata update: {str(e)}{_RESET}")
            self.log_activity("Summarization Failed", str(e), "error")
            traceback.print_exc()
            if pm.active_phase:
                pm.error_phase(pm.active_phase, str(e))
            pm.end_turn()
            pm.end_session(publish=False)
            return None

    def _process_subject_parallel(
        self,
        subject_name: str,
        data: dict,
        schema_class: ParsedSchemaClass,
        worker_state: dict,
        worker_custom_state: dict,
        history_path: Path,
        exchange: tuple[str, str],
        locked_pm: "_LockedPhaseManager",
        real_history: list | None = None,
    ) -> dict:
        """Parallel subject worker: one DataSummarizer per thread.

        Mirrors process_subject_update's stop semantics; the LLM-call path and the
        DataSummarizer both early-return on runtime.stop_everything. The worker's own
        subject dict in ``worker_state`` is the live object (see
        ``_build_worker_all_subjects``), so its writes land in the shared state for the
        post-loop chapter/arc checks.
        """
        try:
            check_stop()
        except StopRequested:
            save_json(data, history_path / f"{subject_name}.json")
            return data
        # Deferred import: data_summarizer imports Summarizer at module level
        # (circular), so DataSummarizer is imported locally like in
        # summarize_latest_state.
        from ..data_summarizer import DataSummarizer
        ds = DataSummarizer(
            self,
            exchange,
            worker_custom_state,
            history_path,
            self.last.schema_parser,
            worker_state,
            locked_pm,
            real_history=real_history,
        )
        return ds.generate(subject_name, data, schema_class)

    def backtrack_history(self, history: History, history_path: Path) -> bool:
        """Seed an empty turn dir from the longest saved prefix of `history`.

        Editing an earlier message changes the hash of every later turn, so the
        turn dir computed for the edited history is new and empty. The state at
        that point in the story is the turn of the longest prefix that still has
        a saved turn. Returns whether anything was copied.
        """
        ancestor = TurnStore.for_turn(history_path).seed_from_ancestor(history, history_path)
        if ancestor is None:
            return False
        log.info(f"{_SUCCESS}Seeded {Path(history_path).name} from saved turn {ancestor.name}{_RESET}")
        return True

    @staticmethod
    def format_number(num: int):
        """Convert an integer to a pretty string. Currently, it just stringifies the number."""
        return str(num)

    def format_dialogue(self, state: dict, partial_history: History, offset: int = 0):
        """Format ``partial_history`` into a labelled dialogue string.

        ``offset`` is the number of complete exchanges preceding the window, so each
        line carries its ABSOLUTE message index (even = name1's turn, odd = name2's
        reply) rather than a rank within the window. Default 0 is correct only for
        callers passing the full history.
        """
        # # Copied from modules.chat
        # from functools import partial
        # from jinja2.sandbox import ImmutableSandboxedEnvironment

        # jinja_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        # chat_template = jinja_env.from_string(state["chat_template_str"])
        # chat_renderer = partial(
        #     chat_template.render,
        #     add_generation_prompt=False,
        #     name1=state["name1"],
        #     name2=state["name2"],
        # )
        # messages = []
        # for exchange in partial_history:
        #     if exchange[0] and exchange[0] != "<|BEGIN-VISIBLE-CHAT|>":
        #         messages.append({"role": "user", "content": exchange[0]})
        #     if exchange[1]:
        #         messages.append({"role": "assistant", "content": exchange[1]})
        # return chat_renderer(messages=messages)

        name1 = state["name1"]
        name2 = state["name2"]
        messages = []
        i = -1
        for exchange in partial_history:
            if exchange[0]:
                i += 1
                if exchange[0] != "<|BEGIN-VISIBLE-CHAT|>":
                    messages.append(f"§{offset * 2 + i}§ {name1}: {exchange[0]}")
            if exchange[1]:
                i += 1
                messages.append(f"§{offset * 2 + i}§ {name2}: {exchange[1]}")
        return "\n\n".join(messages)

