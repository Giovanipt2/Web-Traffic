"""Exponential smoothing and (S)ARIMA forecasters for the weekly backtest (Step 4, Q13-Q14).

Every forecaster follows the protocol of ``experiment.run_backtest``: it receives the raw
daily history before the origin (NaN for unusable days) and returns seven forecasts.
Inside, using the history only:

1. bursts are capped with the training-fitted rule of Q5 (optional);
2. missing days are filled causally (same weekday one week earlier);
3. the series is log-transformed (Q11);
4. the model is fitted and forecast on the log scale;
5. forecasts are returned to requests per day with ``exp``, i.e. the forecast median
   under a log-normal error, which is the natural point forecast for the MAE.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .cleaning import BurstRule, apply_burst_rule, causal_fill
from .experiment import Forecaster

SEASON = 7


# --------------------------------------------------------------------------- #
# Input preparation (history only)
# --------------------------------------------------------------------------- #
def prepare_log_input(history: pd.Series, rule: BurstRule | None, season: int = SEASON) -> pd.Series:
    """Build the log model input from a history, without any later observation.

    Args:
        history: Raw daily target before the origin (NaN for unusable days).
        rule: Burst rule fitted on training; ``None`` keeps the bursts uncapped.
        season: Seasonal period used by the causal fill.

    Returns:
        Complete daily log series (regular ``freq='D'`` index, leading NaN removed).
    """
    values = apply_burst_rule(history, rule)["capped"] if rule is not None else history
    filled = causal_fill(values, season).dropna()
    return np.log(filled).asfreq("D")


# --------------------------------------------------------------------------- #
# Model specifications
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ETSSpec:
    """Additive ETS on log counts (multiplicative effects on the original scale).

    Attributes:
        name: Label used in tables.
        trend: ``None`` (no trend) or ``"add"``.
        damped: Damp the trend (only with ``trend="add"``).
        seasonal: ``None`` or ``"add"`` (weekly, period 7).
        cap_bursts: Cap bursts with the training rule before fitting.
    """

    name: str
    trend: str | None = None
    damped: bool = False
    seasonal: str | None = "add"
    cap_bursts: bool = True


@dataclass(frozen=True)
class SARIMASpec:
    """SARIMA on log counts.

    Attributes:
        name: Label used in tables.
        order: Non-seasonal ``(p, d, q)``.
        seasonal_order: Seasonal ``(P, D, Q, s)``.
        cap_bursts: Cap bursts with the training rule before fitting.
    """

    name: str
    order: tuple[int, int, int] = (0, 1, 1)
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, SEASON)
    cap_bursts: bool = True


def fit_ets(z: pd.Series, spec: ETSSpec):
    """Fit an ETS model by maximum likelihood on a complete log series."""
    model = ETSModel(z, error="add", trend=spec.trend, damped_trend=spec.damped,
                     seasonal=spec.seasonal, seasonal_periods=SEASON if spec.seasonal else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False)


def fit_sarima(z: pd.Series, spec: SARIMASpec):
    """Fit a SARIMA model by maximum likelihood (state space) on a complete log series."""
    model = SARIMAX(z, order=spec.order, seasonal_order=spec.seasonal_order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False)


def make_forecaster(spec: ETSSpec | SARIMASpec, rule: BurstRule) -> Forecaster:
    """Turn a specification into a forecaster usable by ``experiment.run_backtest``.

    Args:
        spec: ETS or SARIMA specification.
        rule: Burst rule fitted on the training period (used if ``spec.cap_bursts``).

    Returns:
        A function ``(history, horizon) -> forecasts in requests per day``.
    """
    fit = fit_ets if isinstance(spec, ETSSpec) else fit_sarima

    def forecaster(history: pd.Series, horizon: int) -> np.ndarray:
        z = prepare_log_input(history, rule if spec.cap_bursts else None)
        result = fit(z, spec)
        return np.exp(np.asarray(result.forecast(horizon), dtype=float))

    return forecaster


def describe_fit(result) -> pd.Series:
    """Estimated parameters of a fitted model, with its AIC and log-likelihood."""
    params = pd.Series(np.asarray(result.params, dtype=float), index=list(result.param_names))
    return pd.concat([params, pd.Series({"AIC": result.aic, "log-likelihood": result.llf})])


# --------------------------------------------------------------------------- #
# Residual diagnostics
# --------------------------------------------------------------------------- #
def residuals_on_observed(result, observed: pd.Series, burn_in: int = 2 * SEASON) -> pd.Series:
    """In-sample one-step residuals (log scale) on observed days only.

    Days filled by the causal procedure are excluded, because their "observations" are
    copies, and so are the first ``burn_in`` days, where the state is still initialising.

    Args:
        result: Fitted ETS or SARIMA result.
        observed: Boolean daily mask of usable target days.
        burn_in: Initial days discarded.
    """
    residuals = pd.Series(np.asarray(result.resid, dtype=float), index=result.model.data.row_labels)
    residuals = residuals.iloc[burn_in:]
    return residuals.loc[observed.reindex(residuals.index, fill_value=False).to_numpy()]


def residual_summary(residuals: pd.Series, lags: tuple[int, ...] = (7, 14, 28), top: int = 5) -> dict[str, pd.DataFrame]:
    """Remaining level, serial dependence and largest errors of a residual series.

    Args:
        residuals: Residuals on observed days (gaps may be present in the index).
        lags: Lags of the Ljung-Box test (H0: no autocorrelation up to the lag).
        top: Number of largest absolute residuals listed.

    Returns:
        ``level`` (mean, std, t-statistic of the mean, share of |z| > 3), ``ljung_box``
        and ``largest`` (dates, residual, standardised residual, multiplicative error).
    """
    mean, std, n = residuals.mean(), residuals.std(), len(residuals)
    z = (residuals - mean) / std
    level = pd.Series({"n": n, "mean": mean, "std": std, "t-statistic of mean": mean / (std / np.sqrt(n)),
                       "share |z| > 3": float((z.abs() > 3).mean()),
                       "excess kurtosis": float(residuals.kurt())})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Observed days are concatenated (gaps skipped), an approximation for the few missing days.
        ljung = acorr_ljungbox(residuals.to_numpy(), lags=list(lags))
    ljung.index = [f"lag {lag}" for lag in lags]
    largest = residuals.loc[residuals.abs().sort_values(ascending=False).index[:top]]
    largest = pd.DataFrame({"weekday": largest.index.day_name(), "residual (log)": largest,
                            "z": z.loc[largest.index], "actual / fitted": np.exp(largest)})
    return {"level": level.to_frame("value"), "ljung_box": ljung, "largest": largest}


def training_fit_table(specs: list[ETSSpec | SARIMASpec], history: pd.Series, rule: BurstRule,
                       lags: tuple[int, ...] = (7, 14, 28)) -> pd.DataFrame:
    """Fit each specification on a history and summarise its in-sample quality.

    Args:
        specs: Candidate specifications.
        history: Raw daily target (e.g. the initial training period).
        rule: Burst rule fitted on training.
        lags: Ljung-Box lags reported.

    Returns:
        Per specification: AIC (comparable only within a family fitted on the same input),
        residual standard deviation on observed days and Ljung-Box p-values.
    """
    rows = {}
    for spec in specs:
        z = prepare_log_input(history, rule if spec.cap_bursts else None)
        result = (fit_ets if isinstance(spec, ETSSpec) else fit_sarima)(z, spec)
        summary = residual_summary(residuals_on_observed(result, history.notna()), lags)
        rows[spec.name] = {"AIC": result.aic, "residual std (log)": summary["level"].loc["std", "value"],
                           **{f"Ljung-Box p, {lag}": summary["ljung_box"].loc[lag, "lb_pvalue"]
                              for lag in summary["ljung_box"].index}}
    return pd.DataFrame(rows).T
