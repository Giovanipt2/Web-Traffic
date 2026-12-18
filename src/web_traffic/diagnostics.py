"""Training-period diagnostics: transformation, differencing, ACF/PACF, STL, stationarity (Step 3, Q11).

All functions are meant to be called on the initial training period only, so that the
transformation and differencing chosen here never use validation or test information.
Functions that need a complete series (PACF, STL, unit-root tests) receive the causal
model input of Q5 (bursts capped, gaps filled from the past); the ACF can also be
computed on the raw series with gaps left missing, as a robustness check.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL, DecomposeResult
from statsmodels.tsa.stattools import acf, adfuller, kpss


def transform_candidates(z: pd.Series, season: int = 7) -> dict[str, pd.Series]:
    """Candidate operations on a log series: level, first, seasonal and both differences.

    Args:
        z: Log-transformed daily series.
        season: Seasonal period in days.

    Returns:
        ``{label: series}`` for ``log y``, ``Δ log y``, ``Δ7 log y`` and ``Δ Δ7 log y``.
    """
    return {"log y": z, "Δ log y": z.diff(), f"Δ{season} log y": z.diff(season),
            f"Δ Δ{season} log y": z.diff(season).diff()}


def acf_at_lags(series: dict[str, pd.Series], lags: tuple[int, ...] = (1, 7, 14, 28)) -> pd.DataFrame:
    """Autocorrelation of each series at selected lags (missing values handled conservatively).

    Args:
        series: ``{label: series}``; NaN values are skipped pair by pair.
        lags: Lags reported.

    Returns:
        Series labels x lags, plus the approximate 95 % band ``±1.96/sqrt(n)``.
    """
    rows = {}
    for label, values in series.items():
        clean = values.loc[values.first_valid_index():]  # drop the leading NaN created by differencing
        coefficients = acf(clean.to_numpy(dtype=float), nlags=max(lags), missing="conservative")
        rows[label] = {f"lag {lag}": coefficients[lag] for lag in lags}
        rows[label]["95% band"] = 1.96 / np.sqrt(clean.notna().sum())
    return pd.DataFrame(rows).T


def stationarity_tests(series: dict[str, pd.Series]) -> pd.DataFrame:
    """ADF and KPSS tests for each series (NaN dropped).

    ADF H0: the series has a unit root (non-stationary); a small p-value rejects it.
    KPSS H0: the series is level-stationary; a small p-value rejects stationarity.
    KPSS p-values are truncated to [0.01, 0.10] by the look-up table.

    Args:
        series: ``{label: series}``.

    Returns:
        One row per series with both statistics and p-values.
    """
    rows = {}
    for label, values in series.items():
        x = values.dropna().to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # statsmodels deprecation notices and KPSS table bounds
            adf_stat, adf_p, *_ = adfuller(x, autolag="AIC")
            kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
        rows[label] = {"ADF statistic": adf_stat, "ADF p-value (H0: unit root)": adf_p,
                       "KPSS statistic": kpss_stat, "KPSS p-value (H0: stationary)": kpss_p, "n": len(x)}
    return pd.DataFrame(rows).T


def mean_std_relation(y: pd.Series, min_days: int = 20) -> tuple[pd.DataFrame, pd.Series]:
    """Relation between monthly level and monthly spread, on the raw and the log scale.

    If the standard deviation grows proportionally with the mean (slope near 1 in a
    log-log regression), a log transformation stabilises the variance.

    Args:
        y: Raw daily series (NaN for unusable days).
        min_days: Minimum observed days for a month to be used.

    Returns:
        The monthly table (mean, std, mean and std of log y) and a summary with the
        log-log slope of std on mean, the correlation between level and spread on both
        scales and the Box-Cox lambda estimated by maximum likelihood.
    """
    grouped = y.groupby(y.index.to_period("M"))
    table = pd.DataFrame({"observed_days": grouped.count(), "mean": grouped.mean(), "std": grouped.std()})
    log_grouped = np.log(y).groupby(y.index.to_period("M"))
    table["mean_log"], table["std_log"] = log_grouped.mean(), log_grouped.std()
    table = table.loc[table["observed_days"] >= min_days]
    slope = np.polyfit(np.log(table["mean"]), np.log(table["std"]), 1)[0]
    _, boxcox_lambda = stats.boxcox(y.dropna().to_numpy(dtype=float))
    summary = pd.Series({
        "months_used": len(table),
        "log-log slope of std on mean": slope,
        "corr(mean, std), raw scale": table["mean"].corr(table["std"]),
        "corr(mean, std), log scale": table["mean_log"].corr(table["std_log"]),
        "Box-Cox lambda (MLE)": boxcox_lambda,
    })
    return table, summary


def stl_decomposition(z: pd.Series, period: int = 7) -> DecomposeResult:
    """Robust STL decomposition (trend, weekly seasonal, remainder) of a complete series."""
    return STL(z, period=period, robust=True).fit()


def component_strength(result: DecomposeResult) -> pd.Series:
    """Strength of trend and seasonality (Wang, Smith & Hyndman), between 0 and 1.

    ``F_T = max(0, 1 - Var(R) / Var(T + R))`` and ``F_S = max(0, 1 - Var(R) / Var(S + R))``.
    """
    remainder, trend, seasonal = result.resid, result.trend, result.seasonal
    return pd.Series({
        "trend strength": max(0.0, 1 - remainder.var() / (trend + remainder).var()),
        "weekly seasonal strength": max(0.0, 1 - remainder.var() / (seasonal + remainder).var()),
        "seasonal amplitude (max-min of mean weekly profile, log)":
            float(seasonal.groupby(seasonal.index.day_of_week).mean().pipe(lambda s: s.max() - s.min())),
    })
