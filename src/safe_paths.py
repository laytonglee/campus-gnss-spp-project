"""Confine user-supplied CLI paths to the project directory."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    """Resolve a CLI path and reject anything outside the project directory."""
    root = os.path.realpath(PROJECT_ROOT)
    resolved = os.path.realpath(os.path.join(root, os.path.expanduser(value)))
    if os.path.commonpath([root, resolved]) != root:
        raise ValueError(f"Path must be inside the project directory: {value}")
    return Path(resolved)
