"""Project root and data helpers for notebooks under tasks_notebooks/."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def project_root() -> Path:
    cwd = Path.cwd().resolve()
    if cwd.name == "tasks_notebooks":
        return cwd.parent
    # already at root, or running from src/
    if (cwd / "data").is_dir():
        return cwd
    if (cwd.parent / "data").is_dir():
        return cwd.parent
    return cwd


def ensure_src_on_path() -> Path:
    root = project_root()
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def load_json(relative: str):
    root = project_root()
    return json.loads((root / relative).read_text(encoding="utf-8"))


def load_text(relative: str) -> str:
    root = project_root()
    return (root / relative).read_text(encoding="utf-8")
