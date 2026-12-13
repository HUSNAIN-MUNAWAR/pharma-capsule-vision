"""Keep direct script execution bound to this checkout's source tree."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_local_source() -> None:
    """Put this repository's ``src`` directory ahead of editable installs."""
    source_dir = str(Path(__file__).resolve().parents[1] / "src")
    while source_dir in sys.path:
        sys.path.remove(source_dir)
    sys.path.insert(0, source_dir)
