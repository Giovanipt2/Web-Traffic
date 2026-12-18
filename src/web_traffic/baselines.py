"""Persistence and weekly seasonal naive baselines with a causal fallback (Step 3, Q12).

Let ``t`` be the last completed day before the Monday origin and ``h = 1..7``:

* persistence: ``y_hat(t+h) = y(t)``;
* weekly seasonal naive: ``y_hat(t+h) = y(t+h-7)`` (same weekday of the previous week).

When the required value is missing, the fallback looks only further back in time:
persistence uses the last observed day; the seasonal naive uses the same weekday one,
two, ... ``max_weeks`` weeks earlier, then the last observed day. Missing target days
are never filled: the original target mask is kept for scoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _last_observed_day(history: pd.Series) -> pd.Timestamp:
    """Most recent day of ``history`` with a usable value.

    Raises:
        ValueError: If the history has no usable value.
    """
    observed = history.dropna()
    if observed.empty:
        raise ValueError("The history contains no usable value")
    return observed.index[-1]


def persistence_sources(history: pd.Series, horizon: int = 7) -> pd.DataFrame:
    """Days whose values the persistence forecast uses for each horizon.

    Args:
        history: Daily target before the origin (NaN for unusable days).
        horizon: Number of forecast days.

    Returns:
        One row per horizon with the required day (``t``) and the day actually used.
    """
    t = history.index[-1]
    used = t if pd.notna(history.loc[t]) else _last_observed_day(history)
    return pd.DataFrame({"horizon": range(1, horizon + 1), "required_day": t, "used_day": used})


def seasonal_naive_sources(history: pd.Series, horizon: int = 7, season: int = 7,
                           max_weeks: int = 4) -> pd.DataFrame:
    """Days whose values the weekly seasonal naive forecast uses for each horizon.

    Args:
        history: Daily target before the origin (NaN for unusable days).
        horizon: Number of forecast days (at most ``season``).
        season: Seasonal period in days.
        max_weeks: Number of earlier same-weekday values tried before falling back to
            the last observed day.

    Returns:
        One row per horizon with the required day (``t + h - 7``) and the day used.
    """
    t = history.index[-1]
    rows = []
    for h in range(1, horizon + 1):
        required = t + pd.Timedelta(days=h - season)
        used = None
        for weeks in range(max_weeks):
            candidate = required - pd.Timedelta(days=season * weeks)
            if candidate in history.index and pd.notna(history.loc[candidate]):
                used = candidate
                break
        rows.append({"horizon": h, "required_day": required,
                     "used_day": used if used is not None else _last_observed_day(history)})
    return pd.DataFrame(rows)


def persistence(history: pd.Series, horizon: int = 7) -> np.ndarray:
    """Persistence forecast: the last completed day repeated over the horizon."""
    sources = persistence_sources(history, horizon)
    return history.loc[sources["used_day"]].to_numpy(dtype=float)


def seasonal_naive(history: pd.Series, horizon: int = 7) -> np.ndarray:
    """Weekly seasonal naive forecast: each weekday takes its value of the previous week."""
    sources = seasonal_naive_sources(history, horizon)
    return history.loc[sources["used_day"]].to_numpy(dtype=float)


def fallback_report(y: pd.Series, origins: pd.DatetimeIndex, horizon: int = 7) -> pd.DataFrame:
    """List every forecast where a baseline needed its fallback.

    Args:
        y: Daily target (NaN for unusable days).
        origins: Monday origins.
        horizon: Number of forecast days.

    Returns:
        One row per (method, origin, horizon) whose required day was missing, with the
        required and the used day.
    """
    rows = []
    for origin in origins:
        history = y.loc[: origin - pd.Timedelta(days=1)]
        for method, sources in (("persistence", persistence_sources(history, horizon)),
                                ("seasonal naive", seasonal_naive_sources(history, horizon))):
            changed = sources.loc[sources["required_day"] != sources["used_day"]]
            for row in changed.itertuples():
                rows.append({"method": method, "origin": origin.date(), "horizon": row.horizon,
                             "required_day": row.required_day.date(), "used_day": row.used_day.date()})
    return pd.DataFrame(rows, columns=["method", "origin", "horizon", "required_day", "used_day"])
