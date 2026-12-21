import json
from os import PathLike
from pathlib import Path

import jsonc

from .console import _ERROR, _RESET
from .log import log


def load_json(file_path: PathLike, verbose: bool = False) -> dict:
    """Load a JSON file. A missing file yields {}, a corrupt one raises."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return jsonc.load(f)
    except FileNotFoundError:
        if verbose:
            log.info(f"Warning: Could not load {file_path}, returning empty dict")
        return {}
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"{file_path}: {e.msg}", e.doc, e.pos) from None


def save_json(data: dict, file_path: PathLike) -> bool:
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        log.error(f"{_ERROR}Error saving {file_path}: {str(e)}{_RESET}")
        return False


def validate_path(path: PathLike) -> Path | None:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        return None
    return path
