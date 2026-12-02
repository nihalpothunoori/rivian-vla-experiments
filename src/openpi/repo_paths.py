"""Repository-root resolution, so nothing has to hardcode an absolute path.

Until 2026-08-05 twelve modules each carried ``REPO = pathlib.Path("/home/ubuntu/openpi")``,
which meant the quantization and prune/distill code only ran on one machine, at one path.
Some of those constants were also baked into bytecode-only modules and were therefore
unfixable; those have since been reimplemented in source, so the last blocker is gone.

Resolution order:

1. ``$OPENPI_ROOT`` if set — use this when the checkout and the data live apart, e.g. a
   read-only clone with ``outputs/`` on a mounted volume.
2. Otherwise the checkout root, derived from this file's location
   (``<root>/src/openpi/repo_paths.py`` → ``<root>``). Correct for an editable install and
   for running straight out of a clone.

Importing this module has no side effects and pulls in nothing from ``openpi``, so it is
safe to import from anywhere in the package.
"""

from __future__ import annotations

import os
import pathlib


def repo_root() -> pathlib.Path:
    """The repository root. Honours ``$OPENPI_ROOT``, else derives it from this file."""
    env = os.environ.get("OPENPI_ROOT")
    if env:
        return pathlib.Path(env).expanduser().resolve()
    # <root>/src/openpi/repo_paths.py -> parents[0]=openpi, [1]=src, [2]=<root>
    return pathlib.Path(__file__).resolve().parents[2]


REPO = repo_root()

#: Large artifacts (teacher checkpoint, calibration sets, prune/distill candidates).
#: Gitignored, and not necessarily inside the checkout — point ``$OPENPI_ROOT`` elsewhere,
#: or override this per call site, if the data lives on another volume.
OUTPUTS = REPO / "outputs"

__all__ = ["OUTPUTS", "REPO", "repo_root"]
