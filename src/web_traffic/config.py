"""Project-wide paths and constants shared by the notebook and the analysis modules."""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

#: Repository root (``src/web_traffic/config.py`` -> two levels up from ``src``).
BASE_DIR: Path = Path(__file__).resolve().parents[2]
#: Parent folder holding the 35 monthly folders (``202304`` ... ``202602``).
DATA_DIR: Path = BASE_DIR / "data"
#: Folder where ``cdsl_demo/prepare_data.py`` writes its CSV outputs.
OUTPUT_DIR: Path = BASE_DIR / "outputs"
#: Supplied preparation script (reused, not modified).
PREPARE_SCRIPT: Path = BASE_DIR / "cdsl_demo" / "prepare_data.py"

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
