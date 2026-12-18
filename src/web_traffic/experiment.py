"""Forecasting experiment: chronological split, weekly backtest and scoring (Step 3).

The last 16 complete Monday-to-Sunday weeks of the event-date range are split into
8 validation and 8 test weeks; every earlier day is initial training; a partial final
week stays outside the comparison. At 00:00 JST each Monday a method receives only the
days before the origin (expanding window), is refitted, and forecasts the seven days of
the week without any update. Every method is scored on the same observed target days.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: A forecasting method: receives the daily history strictly before the origin
#: (NaN for unusable days) and the horizon, returns ``horizon`` forecasts.
Forecaster = Callable[[pd.Series, int], np.ndarray]


@dataclass(frozen=True)
class Split:
    """Dates (inclusive, JST calendar days) of the experiment periods."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    excluded_start: pd.Timestamp | None
    excluded_end: pd.Timestamp | None

    def periods(self) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """Return ``{period name: (first day, last day)}`` for the three compared periods."""
        return {"training": (self.train_start, self.train_end),
                "validation": (self.val_start, self.val_end),
                "test": (self.test_start, self.test_end)}

    def label(self, dates: pd.DatetimeIndex) -> pd.Series:
        """Label each date as training, validation, test or excluded."""
        labels = pd.Series("excluded", index=dates)
        for name, (start, end) in self.periods().items():
            labels[(dates >= start) & (dates <= end)] = name
        return labels

    def summary(self, observed: pd.Series) -> pd.DataFrame:
        """Tabulate each period's dates, calendar days and usable (observed) days.

        Args:
            observed: Boolean daily series, True when the daily total is usable.
        """
        rows = []
        bounds = dict(self.periods())
        if self.excluded_start is not None:
            bounds["partial week (excluded)"] = (self.excluded_start, self.excluded_end)
        for name, (start, end) in bounds.items():
            window = observed.loc[start:end]
            rows.append({"period": name, "first_day": start.date(), "last_day": end.date(),
                         "first_weekday": start.day_name(), "last_weekday": end.day_name(),
                         "calendar_days": len(window), "usable_days": int(window.sum()),
                         "missing_days": int((~window).sum())})
        return pd.DataFrame(rows).set_index("period")


def define_split(first_day: pd.Timestamp, last_day: pd.Timestamp,
                 n_val_weeks: int = 8, n_test_weeks: int = 8) -> Split:
    """Build the chronological split from the actual event-date range.

    Args:
        first_day: First JST day of the event-date range.
        last_day: Last JST day of the event-date range.
        n_val_weeks: Number of validation weeks.
        n_test_weeks: Number of test weeks.

    Returns:
        The :class:`Split`; the test period ends on the last Sunday contained in the range.

    Raises:
        ValueError: If the range is too short to hold the evaluation weeks.
    """
    first_day, last_day = pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize()
    test_end = last_day - pd.Timedelta(days=(last_day.day_of_week + 1) % 7)  # last Sunday <= last_day
    test_start = test_end - pd.Timedelta(weeks=n_test_weeks) + pd.Timedelta(days=1)
    val_start = test_start - pd.Timedelta(weeks=n_val_weeks)
    if val_start <= first_day:
        raise ValueError("The event-date range is too short for the requested evaluation weeks")
    excluded = (test_end + pd.Timedelta(days=1), last_day) if last_day > test_end else (None, None)
    return Split(train_start=first_day, train_end=val_start - pd.Timedelta(days=1),
                 val_start=val_start, val_end=test_start - pd.Timedelta(days=1),
                 test_start=test_start, test_end=test_end,
                 excluded_start=excluded[0], excluded_end=excluded[1])


# --------------------------------------------------------------------------- #
# Question 9: origins, week coverage and information available at each origin
# --------------------------------------------------------------------------- #
def forecast_origins(split: Split, period: str) -> pd.DatetimeIndex:
    """Mondays (00:00 JST) that open each week of ``period`` (``validation`` or ``test``).

    Raises:
        ValueError: If ``period`` is not an evaluation period.
    """
    if period not in ("validation", "test"):
        raise ValueError("period must be 'validation' or 'test'")
    start, end = split.periods()[period]
    return pd.date_range(start, end, freq="W-MON")


def history_before(y: pd.Series, origin: pd.Timestamp) -> pd.Series:
    """Daily history available at ``origin``: every day strictly before it."""
    return y.loc[: origin - pd.Timedelta(days=1)]


def origin_table(y: pd.Series, split: Split, horizon: int = 7) -> pd.DataFrame:
    """Describe every forecast origin of validation and test.

    Args:
        y: Daily target with NaN for unusable days.
        split: Experiment split.
        horizon: Days forecast from each origin.

    Returns:
        One row per origin: period, origin, last day of the forecast week, last history
        day, usable history days (expanding window), observed target days and the
        dates of missing target days.
    """
    rows = []
    for period in ("validation", "test"):
        for origin in forecast_origins(split, period):
            history = history_before(y, origin)
            week = y.loc[origin: origin + pd.Timedelta(days=horizon - 1)]
            rows.append({
                "period": period, "origin": origin.date(), "week_end": week.index[-1].date(),
                "last_history_day": history.index[-1].date(),
                "history_usable_days": int(history.notna().sum()),
                "observed_target_days": int(week.notna().sum()),
                "missing_target_days": ", ".join(d.strftime("%m-%d") for d in week.index[week.isna()]),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Question 10: weekly refitting with an expanding window
# --------------------------------------------------------------------------- #
@dataclass
class BacktestResult:
    """Forecasts and timings of one method over a set of weekly origins."""

    name: str
    forecasts: pd.DataFrame
    seconds: pd.Series = field(default_factory=pd.Series)

    @property
    def total_seconds(self) -> float:
        """Total time spent fitting and forecasting over all origins."""
        return float(self.seconds.sum())


def run_backtest(y: pd.Series, origins: pd.DatetimeIndex, forecaster: Forecaster, name: str,
                 horizon: int = 7) -> BacktestResult:
    """Refit a method at every origin on all earlier days and forecast one week.

    At each origin the method receives :func:`history_before` (expanding window: all
    usable days before the origin) and returns ``horizon`` forecasts, which are stored
    as they are: nothing is updated during the forecast week. Fit and forecast time is
    measured per origin.

    Args:
        y: Daily target (raw, NaN for unusable days).
        origins: Monday origins.
        forecaster: Method to evaluate.
        name: Method name.
        horizon: Days forecast from each origin.

    Returns:
        A :class:`BacktestResult` with one row per (origin, horizon): target date,
        forecast, raw actual value, observation flag and last history day.

    Raises:
        RuntimeError: If a history reaches the origin or the method returns a wrong shape.
    """
    rows, seconds = [], {}
    for origin in origins:
        history = history_before(y, origin)
        if history.index[-1] >= origin:
            raise RuntimeError(f"History reaches the origin {origin.date()}")
        start = time.perf_counter()
        forecast = np.asarray(forecaster(history.copy(), horizon), dtype=float)
        seconds[origin] = time.perf_counter() - start
        if forecast.shape != (horizon,):
            raise RuntimeError(f"{name} returned shape {forecast.shape} at {origin.date()}")
        dates = pd.date_range(origin, periods=horizon, freq="D")
        actual = y.reindex(dates)
        for h, (date, value) in enumerate(zip(dates, forecast), start=1):
            rows.append({"origin": origin, "horizon": h, "date": date, "forecast": value,
                         "actual": actual.loc[date], "observed": bool(pd.notna(actual.loc[date])),
                         "last_history_day": history.index[-1]})
    frame = pd.DataFrame(rows).set_index(["origin", "horizon"])
    return BacktestResult(name=name, forecasts=frame, seconds=pd.Series(seconds, name="seconds"))


# --------------------------------------------------------------------------- #
# Scoring on a common set of observed target days
# --------------------------------------------------------------------------- #
def common_mask(results: list[BacktestResult]) -> pd.Series:
    """(origin, horizon) pairs scored for every method: observed target and finite forecasts."""
    mask = results[0].forecasts["observed"].copy()
    for result in results:
        mask &= np.isfinite(result.forecasts["forecast"]).reindex(mask.index, fill_value=False)
    return mask


def score(result: BacktestResult, mask: pd.Series) -> pd.Series:
    """MAE, RMSE (requests per day) and N of a method on the masked pairs."""
    frame = result.forecasts.loc[mask[mask].index]
    error = frame["actual"] - frame["forecast"]
    return pd.Series({"MAE": error.abs().mean(), "RMSE": float(np.sqrt((error ** 2).mean())), "N": len(error)})


def score_table(results: list[BacktestResult], mask: pd.Series | None = None) -> pd.DataFrame:
    """Score several methods on the same pairs (the common mask by default)."""
    mask = common_mask(results) if mask is None else mask
    table = pd.DataFrame({result.name: score(result, mask) for result in results}).T
    table["N"] = table["N"].astype(int)
    table["seconds"] = [result.total_seconds for result in results]
    return table


def error_by(results: list[BacktestResult], by: str, mask: pd.Series | None = None) -> pd.DataFrame:
    """MAE of each method grouped by ``horizon`` or ``origin`` on the common pairs."""
    mask = common_mask(results) if mask is None else mask
    columns = {}
    for result in results:
        frame = result.forecasts.loc[mask[mask].index]
        columns[result.name] = (frame["actual"] - frame["forecast"]).abs().groupby(level=by).mean()
    return pd.DataFrame(columns)
