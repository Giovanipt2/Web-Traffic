"""Descriptive analysis of the full history (Step 2, questions 6-8 and the target choice).

Daily and monthly summaries describe the long view; segment statistics compare level,
variability and weekday profiles across parts of the archive; the monitoring helpers
compare total traffic with traffic excluding declared monitoring. Every statistic that
feeds a modelling decision can be restricted to the training period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .experiment import Split

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# --------------------------------------------------------------------------- #
# Question 6: monthly summaries
# --------------------------------------------------------------------------- #
def monthly_summary(daily: pd.DataFrame, column: str = "requests") -> pd.DataFrame:
    """Summarise a daily count column per event month (JST).

    Args:
        daily: Daily frame (``series.load_daily``) with an ``observed`` mask.
        column: Count column to summarise.

    Returns:
        Per month: calendar days, observed and missing days, total over observed days,
        all recorded requests (including incomplete days), mean and median per observed
        day, a length-adjusted total (mean x calendar days) and mean monitoring per day.
    """
    month = daily.index.to_period("M")
    grouped = daily.groupby(month)
    table = pd.DataFrame({
        "calendar_days": grouped.size(),
        "observed_days": grouped["observed"].sum().astype(int),
        "total_observed_days": grouped[column].sum(min_count=1),
        "requests_recorded": grouped["requests_recorded"].sum(),
        "mean_per_observed_day": grouped[column].mean(),
        "median_per_observed_day": grouped[column].median(),
        "monitor_per_day": grouped["monitor_requests"].mean(),
    })
    table["missing_days"] = table["calendar_days"] - table["observed_days"]
    table["length_adjusted_total"] = table["mean_per_observed_day"] * table["calendar_days"]
    table["days_in_month"] = table.index.days_in_month
    table.index.name = "event_month"
    order = ["days_in_month", "calendar_days", "observed_days", "missing_days", "total_observed_days",
             "requests_recorded", "mean_per_observed_day", "median_per_observed_day",
             "length_adjusted_total", "monitor_per_day"]
    return table[order]


# --------------------------------------------------------------------------- #
# Question 7: segments, level, variability, weekday profiles, annual structure
# --------------------------------------------------------------------------- #
def define_segments(daily: pd.DataFrame, split: Split, min_gap_days: int = 14) -> pd.DataFrame:
    """Cut the archive into comparable parts.

    The training period is cut at every calendar-year boundary and at every gap of at
    least ``min_gap_days`` missing days; validation and test form their own segments.

    Args:
        daily: Daily frame with an ``observed`` mask.
        split: Experiment split.
        min_gap_days: Minimum length of a gap that separates two segments.

    Returns:
        One row per segment with its name, first and last observed day.
    """
    train = daily.loc[split.train_start:split.train_end]
    missing = ~train["observed"]
    run_id = (missing != missing.shift()).cumsum()
    long_gap = missing & missing.groupby(run_id).transform("size").ge(min_gap_days)
    keep = train.loc[~long_gap]
    block = (keep.index.to_series().diff().dt.days.fillna(1).gt(1) | keep.index.is_year_start).cumsum()
    rows = []
    for _, days in keep.groupby(block.to_numpy()):
        observed = days.index[days["observed"].to_numpy()]
        if len(observed):
            start, end = observed.min(), observed.max()
            rows.append({"segment": f"train {start:%Y-%m-%d} to {end:%Y-%m-%d}", "start": start, "end": end})
    rows += [{"segment": "validation", "start": split.val_start, "end": split.val_end},
             {"segment": "test", "start": split.test_start, "end": split.test_end}]
    return pd.DataFrame(rows).set_index("segment")


def segment_summary(daily: pd.DataFrame, segments: pd.DataFrame, column: str = "requests") -> pd.DataFrame:
    """Level and variability of a daily column in each segment (observed days only).

    Args:
        daily: Daily frame.
        segments: Output of :func:`define_segments`.
        column: Count column to describe.

    Returns:
        Per segment: observed days, mean, median, standard deviation, coefficient of
        variation, robust spread (IQR / median), standard deviation of log counts,
        95th percentile, maximum and monitoring share of the requests.
    """
    rows = []
    for name, (start, end) in segments[["start", "end"]].iterrows():
        window = daily.loc[start:end]
        y = window[column].dropna()
        rows.append({
            "segment": name, "observed_days": len(y), "mean": y.mean(), "median": y.median(),
            "std": y.std(), "cv": y.std() / y.mean(),
            "iqr_over_median": (y.quantile(0.75) - y.quantile(0.25)) / y.median(),
            "std_log": np.log(y).std(), "p95": y.quantile(0.95), "max": y.max(),
            "monitor_share": window["monitor_requests"].sum() / window["requests"].sum(),
        })
    return pd.DataFrame(rows).set_index("segment")


def weekday_profile(daily: pd.DataFrame, segments: pd.DataFrame, column: str = "requests") -> pd.DataFrame:
    """Relative weekday profile per segment.

    Each value is the median, over the segment's complete weeks, of the ratio between a
    day and the mean of its own Monday-Sunday week. Using within-week ratios removes the
    level changes between weeks, so profiles of segments with different levels compare.

    Args:
        daily: Daily frame.
        segments: Output of :func:`define_segments`.
        column: Count column.

    Returns:
        Segments x weekdays (Mon..Sun); 1.0 means an average day of the week.
    """
    y = daily[column]
    week = y.index.to_period("W-SUN")
    weekly_mean = y.groupby(week).transform(lambda values: values.mean() if values.notna().all() else np.nan)
    ratio = y / weekly_mean
    rows = {}
    for name, (start, end) in segments[["start", "end"]].iterrows():
        window = ratio.loc[start:end].dropna()
        rows[name] = window.groupby(window.index.day_of_week).median().reindex(range(7)).to_numpy()
    return pd.DataFrame(rows, index=WEEKDAYS).T


def weekday_effect_test(y: pd.Series, end: pd.Timestamp) -> pd.Series:
    """Kruskal-Wallis test of a weekday effect on detrended log counts, up to ``end``.

    H0: the seven weekdays share the same distribution of ``log(y)`` minus its centred
    7-day mean (which removes slow level changes). A small p-value supports a weekly
    seasonal component.

    Args:
        y: Daily counts (NaN when unusable).
        end: Last day used (the end of training).

    Returns:
        Test statistic, p-value, number of days used and the max/min ratio of the
        weekday medians (in the original scale).
    """
    log_y = np.log(y.loc[:end])
    detrended = (log_y - log_y.rolling(7, center=True, min_periods=7).mean()).dropna()
    groups = [values.to_numpy() for _, values in detrended.groupby(detrended.index.day_of_week)]
    statistic, p_value = stats.kruskal(*groups)
    medians = detrended.groupby(detrended.index.day_of_week).median()
    return pd.Series({"kruskal_H": statistic, "p_value": p_value, "days_used": len(detrended),
                      "max_over_min_weekday_ratio": float(np.exp(medians.max() - medians.min()))})


def rolling_level(daily: pd.DataFrame, column: str = "requests", window: int = 28) -> pd.DataFrame:
    """Centred rolling median and robust spread of a daily column (descriptive only).

    Args:
        daily: Daily frame.
        column: Count column.
        window: Window length in days; at least half of it must be observed.

    Returns:
        Frame with ``median`` and ``iqr_over_median`` over the window.
    """
    y = daily[column]
    roll = y.rolling(window, center=True, min_periods=window // 2)
    median = roll.median()
    iqr = roll.quantile(0.75) - roll.quantile(0.25)
    return pd.DataFrame({"median": median, "iqr_over_median": iqr / median})


def annual_table(monthly: pd.DataFrame, value: str = "mean_per_observed_day") -> pd.DataFrame:
    """Pivot a monthly summary into calendar month x year."""
    frame = monthly.reset_index()
    frame["year"], frame["month"] = frame["event_month"].dt.year, frame["event_month"].dt.month
    return frame.pivot(index="month", columns="year", values=value)


def annual_repetitions(monthly: pd.DataFrame, end: pd.Timestamp, min_days: int = 20) -> pd.DataFrame:
    """Count, per calendar month, the years with enough observed days up to ``end``.

    Args:
        monthly: Output of :func:`monthly_summary`.
        end: Last day considered (the end of training).
        min_days: Minimum observed days for a month to count as one usable repetition.

    Returns:
        Per calendar month: the usable years and their number.
    """
    frame = monthly.loc[monthly.index.end_time <= end + pd.Timedelta(days=1)].reset_index()
    frame = frame.loc[frame["observed_days"] >= min_days]
    years = frame.groupby(frame["event_month"].dt.month)["event_month"].apply(lambda m: list(m.dt.year))
    table = pd.DataFrame({"usable_years": years.reindex(range(1, 13))})
    table["repetitions"] = table["usable_years"].apply(lambda v: len(v) if isinstance(v, list) else 0)
    table.index.name = "month"
    return table


def year_over_year_correlation(annual: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the monthly profiles between pairs of years (common months)."""
    return annual.corr(min_periods=4)


# --------------------------------------------------------------------------- #
# Question 8 and target choice: monitoring traffic
# --------------------------------------------------------------------------- #
def monitoring_regimes(daily: pd.DataFrame, min_days: int = 7, tolerance: float = 0.25) -> pd.DataFrame:
    """Detect step changes in the daily monitoring volume.

    Consecutive observed days stay in the same regime while their monitoring count is
    within ``tolerance`` (relative) of the regime's running median; regimes shorter
    than ``min_days`` are merged into the previous one.

    Args:
        daily: Daily frame with ``monitor_requests``.
        min_days: Minimum regime length.
        tolerance: Relative change that opens a new regime.

    Returns:
        One row per regime: first and last day, observed days, median monitoring per day
        and the equivalent requests per hour.
    """
    m = daily["monitor_requests"].dropna()
    labels, values, current = [], [], []
    regime = 0
    for value in m.to_numpy():
        reference = np.median(current) if current else value
        if current and abs(value - reference) > tolerance * max(reference, 1):
            regime, current = regime + 1, []
        current.append(value)
        labels.append(regime)
    frame = pd.DataFrame({"m": m.to_numpy(), "regime": labels}, index=m.index)
    sizes = frame.groupby("regime").size()
    short = sizes.index[sizes < min_days]
    frame["regime"] = frame["regime"].where(~frame["regime"].isin(short)).ffill().fillna(0)
    frame["regime"] = (frame["regime"] != frame["regime"].shift()).cumsum()
    table = frame.groupby("regime").agg(first_day=("m", lambda s: s.index.min().date()),
                                        last_day=("m", lambda s: s.index.max().date()),
                                        observed_days=("m", "size"), monitor_per_day=("m", "median"))
    table["monitor_per_hour"] = table["monitor_per_day"] / 24
    return table.reset_index(drop=True)


def monitoring_comparison(daily: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Total vs non-monitoring traffic per segment (means per observed day and shares)."""
    rows = []
    for name, (start, end) in segments[["start", "end"]].iterrows():
        window = daily.loc[start:end].loc[lambda f: f["observed"]]
        rows.append({"segment": name, "requests": window["requests"].mean(),
                     "monitor_requests": window["monitor_requests"].mean(),
                     "other_requests": window["other_requests"].mean(),
                     "monitor_share": window["monitor_requests"].sum() / window["requests"].sum()})
    return pd.DataFrame(rows).set_index("segment")


def target_comparison(daily: pd.DataFrame, end: pd.Timestamp,
                      columns: tuple[str, ...] = ("requests", "other_requests")) -> pd.DataFrame:
    """Training-period properties of candidate targets.

    Args:
        daily: Daily frame.
        end: Last training day.
        columns: Candidate target columns.

    Returns:
        Per candidate: mean, CV, std of log counts, lag-1 and lag-7 autocorrelation of log
        counts, weekday-effect statistic and the share of variance of the total explained
        by the candidate (squared correlation with ``requests``).
    """
    train = daily.loc[:end]
    rows = []
    for column in columns:
        y = train[column]
        log_y = np.log(y)
        test = weekday_effect_test(y, end)
        rows.append({"target": column, "mean": y.mean(), "cv": y.std() / y.mean(), "std_log": log_y.std(),
                     "acf_log_lag1": log_y.autocorr(1), "acf_log_lag7": log_y.autocorr(7),
                     "weekday_kruskal_H": test["kruskal_H"], "weekday_p_value": test["p_value"],
                     "corr_with_total": y.corr(train["requests"])})
    return pd.DataFrame(rows).set_index("target")
