"""Project-wide paths and constants shared by the notebook and the analysis modules."""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path


def _project_root() -> Path:
    """Repository root: two levels above this file, or the working directory in the notebook."""
    try:
        return Path(__file__).resolve().parents[2]
    except NameError:  # executed as a notebook cell, where ``__file__`` is undefined
        return Path.cwd()


def _find_prepare_script(root: Path) -> Path:
    """Locate the supplied ``prepare_data.py``: in ``cdsl_demo/`` or directly next to ``data/``."""
    candidates = (root / "cdsl_demo" / "prepare_data.py", root / "prepare_data.py")
    return next((path for path in candidates if path.exists()), candidates[0])


#: Repository root (folder of the notebook).
BASE_DIR: Path = _project_root()
#: Input path: parent folder of the 35 monthly folders (``202304`` ... ``202602``). Edit if needed.
DATA_DIR: Path = BASE_DIR / "data"
#: Folder where the supplied preparation script writes its CSV outputs.
OUTPUT_DIR: Path = BASE_DIR / "outputs"
#: Supplied preparation script (reused, not modified).
PREPARE_SCRIPT: Path = _find_prepare_script(BASE_DIR)

#: Service studied in the project (WordPress).
SERVICE: str = "wp"
#: Japan Standard Time, the aggregation time zone required by the assignment.
JST = timezone(timedelta(hours=9), name="JST")
#: Pandas time-zone string equivalent to JST (no daylight saving time since 1951).
TZ: str = "Asia/Tokyo"
#: Number of hours that must be known for a daily total to be usable.
HOURS_PER_DAY: int = 24
#: Case-insensitive user-agent substrings identifying declared monitoring traffic.
MONITOR_AGENTS: tuple[str, ...] = ("uptimerobot", "elastic-heartbeat")
#: Random seed shared by every stochastic step (neural model, any resampling).
SEED: int = 42
