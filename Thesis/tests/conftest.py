"""Make the in-repo packages importable when the project is not pip-installed.

``thesis_gs`` uses a ``src/`` layout and ``free_boundary_gs`` lives in the
``Free Boundary GS/`` directory; both are normally picked up by the editable
install (``pip install -e .[dev]``). This conftest adds them to ``sys.path`` so
the test suite also runs from a bare checkout / non-project interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "Free Boundary GS"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
