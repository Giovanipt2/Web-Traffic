"""Hourly and daily request series (Step 1, question 4).

The supplied script writes one regular hourly grid shared by all selected services.
These helpers load it for a single service, trim it to that service's own event-date
range, rebuild the daily totals from the hourly bins and check that the counts agree.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import HOURS_PER_DAY, OUTPUT_DIR, SERVICE, TZ

COUNT_COLUMNS = ["requests", "monitor_requests", "other_requests", "declared_bot_requests",
                 "status_1xx", "status_2xx", "status_3xx", "status_4xx", "status_5xx", "status_other",
                 "nonstandard_requests"]


def _trim_to_events(frame: pd.DataFrame, has_events: pd.Series) -> pd.DataFrame:
    """Keep the whole JST days between the first and the last day with records."""
    days = frame.index.normalize()
    observed_days = days[has_events.to_numpy()]
    return frame.loc[(days >= observed_days.min()) & (days <= observed_days.max())]


def load_hourly(service: str = SERVICE, output_dir: Path = OUTPUT_DIR, trim: bool = True) -> pd.DataFrame:
    """Load the regular hourly grid of one service, indexed by the JST hour start.

    Args:
        service: Service to keep (``wp`` by default).
        output_dir: Folder containing ``hourly.csv``.
        trim: Restrict the grid to whole days between the service's first and last
            day with records (the shared grid may start earlier because of other services).

    Returns:
        Hourly frame with a tz-aware ``DatetimeIndex`` (JST). Count columns are NaN
        for hours without records (``has_events`` is False).
    """
    frame = pd.read_csv(output_dir / "hourly.csv")
    frame = frame.loc[frame["service"] == service].copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("time_utc"), utc=True).dt.tz_convert(TZ), name="hour_jst")
    frame = frame.drop(columns=["service", "time_local"]).sort_index()
    return _trim_to_events(frame, frame["has_events"]) if trim else frame


def load_daily(service: str = SERVICE, output_dir: Path = OUTPUT_DIR, trim: bool = True) -> pd.DataFrame:
    """Load the daily table written by the supplied script for one service.

    Args:
        service: Service to keep.
        output_dir: Folder containing ``daily.csv``.
        trim: Restrict to the days between the service's first and last day with records.

    Returns:
        Daily frame indexed by the JST calendar date (``freq='D'``), with a boolean
        ``observed`` column (True when the daily total is usable, i.e. all 24 hours known).
    """
    frame = pd.read_csv(output_dir / "daily.csv")
    frame = frame.loc[frame["service"] == service].copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date_local")), name="date_jst")
    frame = frame.drop(columns=["service"]).sort_index().asfreq("D")
    frame["observed"] = frame["requests"].notna()
    return _trim_to_events(frame, frame["hours_with_events"] > 0) if trim else frame


def aggregate_daily(hourly: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Aggregate an hourly grid into JST calendar days.

    A daily total is defined only when all 24 hourly bins of the day are known
    (``min_count=24``); otherwise it stays missing. ``requests_recorded`` keeps the sum
    of the available records, including on incomplete days.

    Args:
        hourly: Output of :func:`load_hourly`.
        columns: Count columns to aggregate (defaults to :data:`COUNT_COLUMNS`).

    Returns:
        Daily frame indexed by date with hour coverage, usable totals and ``requests_recorded``.
    """
    columns = columns or COUNT_COLUMNS
    day = pd.DatetimeIndex(hourly.index.tz_localize(None).normalize(), name="date_jst")
    grouped = hourly.groupby(day)
    daily = grouped[columns].sum(min_count=HOURS_PER_DAY)
    daily.insert(0, "hours_with_events", grouped["has_events"].sum().astype(int))
    daily.insert(1, "expected_hours", grouped.size())
    daily.insert(2, "requests_recorded", grouped["requests"].sum().astype(int))
    daily["observed"] = daily["requests"].notna()
    return daily.asfreq("D")


def consistency_checks(audit: pd.DataFrame, hourly: pd.DataFrame, daily_rebuilt: pd.DataFrame,
                       daily_script: pd.DataFrame, service: str = SERVICE) -> pd.DataFrame:
    """Check that retained records, hourly bins and daily totals agree.

    Args:
        audit: Audit table (see ``archive.load_audit``).
        hourly: Hourly frame of the service.
        daily_rebuilt: Output of :func:`aggregate_daily`.
        daily_script: Output of :func:`load_daily` (written by the supplied script).
        service: Service checked.

    Returns:
        One row per check with the two compared values and a boolean ``agrees``.
    """
    retained = int(audit.loc[audit["service"] == service, "records_used"].sum())
    monitor_plus_other = hourly["monitor_requests"].sum() + hourly["other_requests"].sum()
    status_sum = hourly[[c for c in hourly.columns if c.startswith("status_") and "fraction" not in c]].sum().sum()
    usable_script = daily_script["requests"].dropna()
    usable_rebuilt = daily_rebuilt["requests"].dropna()
    checks = [
        ("retained records (audit) vs sum of hourly bins", retained, hourly["requests"].sum()),
        ("sum of hourly bins vs sum of daily requests_recorded", hourly["requests"].sum(),
         daily_rebuilt["requests_recorded"].sum()),
        ("monitoring + other vs all requests (hourly)", monitor_plus_other, hourly["requests"].sum()),
        ("sum of response classes vs all requests (hourly)", status_sum, hourly["requests"].sum()),
        ("usable days: rebuilt vs daily.csv", len(usable_rebuilt), len(usable_script)),
        ("usable daily totals: rebuilt vs daily.csv (sum)", usable_rebuilt.sum(), usable_script.sum()),
    ]
    table = pd.DataFrame(checks, columns=["check", "value_a", "value_b"]).set_index("check")
    table["agrees"] = table["value_a"] == table["value_b"]
    return table


def day_coverage(daily: pd.DataFrame) -> pd.Series:
    """Count days by hourly coverage: complete (24 h), partial (1-23 h) and empty (0 h)."""
    hours = daily["hours_with_events"]
    return pd.Series({
        "calendar_days": len(daily),
        "complete_days (24 known hours)": int((hours == HOURS_PER_DAY).sum()),
        "partial_days (1-23 known hours)": int(hours.between(1, HOURS_PER_DAY - 1).sum()),
        "empty_days (0 known hours)": int((hours == 0).sum()),
    })
