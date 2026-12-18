"""Final comparison on the test weeks and interpretation helpers (Step 5, Q15-Q16).

Every table is computed on one common set of (origin, horizon) pairs: target days that are
observed and forecast by every method. Errors are in requests per day on the raw target,
bursts included; filled days are never scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .experiment import BacktestResult, common_mask, error_by, score


def final_table(validation: list[BacktestResult], test: list[BacktestResult], settings: dict[str, str],
                roles: dict[str, str]) -> pd.DataFrame:
    """One table with settings, validation MAE, test MAE/RMSE, N, bias and test time.

    Args:
        validation: Validation backtests (one per method, same names as ``test``).
        test: Test backtests.
        settings: ``{method: description of its frozen settings}``.
        roles: ``{method: role}`` (e.g. baseline, selected, supplementary reference).

    Returns:
        One row per method. ``test mean error`` is the mean of actual minus forecast
        (positive = under-forecast); ``test seconds`` is the total time of the eight
        test fits and forecasts.
    """
    val_mask, test_mask = common_mask(validation), common_mask(test)
    by_name = {result.name: result for result in validation}
    rows = []
    for result in test:
        frame = result.forecasts.loc[test_mask[test_mask].index]
        test_score, val_score = score(result, test_mask), score(by_name[result.name], val_mask)
        rows.append({"method": result.name, "role": roles.get(result.name, ""), "settings": settings.get(result.name, ""),
                     "validation MAE": val_score["MAE"], "test MAE": test_score["MAE"],
                     "test RMSE": test_score["RMSE"], "test N": int(test_score["N"]),
                     "test mean error": float((frame["actual"] - frame["forecast"]).mean()),
                     "test seconds (8 fits)": result.total_seconds})
    return pd.DataFrame(rows).set_index("method")


def weekly_mae(result: BacktestResult, mask: pd.Series) -> pd.Series:
    """MAE of one method per forecast week (origin) on the masked pairs."""
    frame = result.forecasts.loc[mask[mask].index]
    return (frame["actual"] - frame["forecast"]).abs().groupby(level="origin").mean()


def successful_and_difficult_weeks(result: BacktestResult, mask: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Origins of the week with the lowest and the highest MAE for ``result``."""
    weekly = weekly_mae(result, mask)
    return weekly.idxmin(), weekly.idxmax()


def improvement_by_week(reference: BacktestResult, model: BacktestResult, mask: pd.Series) -> pd.DataFrame:
    """Weekly MAE of a model against a reference and the share of the total improvement.

    Args:
        reference: Strongest baseline.
        model: Method compared with it.
        mask: Common scored pairs.

    Returns:
        Per week: both MAEs, the improvement (reference minus model, requests/day), whether
        the model is better and the week's share of the total improvement (sum over weeks).
    """
    table = pd.DataFrame({reference.name: weekly_mae(reference, mask), model.name: weekly_mae(model, mask)})
    table["improvement"] = table[reference.name] - table[model.name]
    table["model better"] = table["improvement"] > 0
    total = table["improvement"].sum()
    table["share of total improvement"] = table["improvement"] / total if total else np.nan
    return table


def paired_error_test(reference: BacktestResult, model: BacktestResult, mask: pd.Series) -> pd.Series:
    """Wilcoxon signed-rank test on the daily absolute-error differences (reference − model).

    H0: the differences are symmetric around zero (no systematic accuracy difference).
    Days are treated as paired observations; serial correlation makes the p-value indicative.

    Returns:
        Mean and median difference (requests/day), share of days where the model is better,
        test statistic, p-value and N.
    """
    index = mask[mask].index
    diff = ((reference.forecasts.loc[index, "actual"] - reference.forecasts.loc[index, "forecast"]).abs()
            - (model.forecasts.loc[index, "actual"] - model.forecasts.loc[index, "forecast"]).abs())
    statistic, p_value = stats.wilcoxon(diff)
    return pd.Series({"mean difference": diff.mean(), "median difference": diff.median(),
                      "share of days model better": float((diff > 0).mean()),
                      "Wilcoxon statistic": statistic, "p-value": p_value, "N": len(diff)})


def level_check_by_week(y: pd.Series, result: BacktestResult) -> pd.DataFrame:
    """Compare, per forecast week, the persistence input and a model's level with the observed week.

    Persistence repeats the last observed day before the origin; a level model forecasts its
    smoothed level. Comparing both with the mean of the observed week shows when the last day
    was atypical (persistence far off) and when the smoothed level lagged a level shift.

    Args:
        y: Raw daily target (NaN for unusable days).
        result: Backtest of the level model.

    Returns:
        Per origin: last observed day and value, mean model forecast, mean of the observed
        week, and both deviations from that mean (requests/day).
    """
    rows = []
    for origin, week in result.forecasts.groupby(level="origin"):
        history = y.loc[: origin - pd.Timedelta(days=1)].dropna()
        observed_mean = week["actual"].mean()
        rows.append({"origin": origin.date(), "last observed day": history.index[-1].date(),
                     "last observed value": history.iloc[-1], "model forecast (mean)": week["forecast"].mean(),
                     "observed week mean": observed_mean,
                     "last value - week mean": history.iloc[-1] - observed_mean,
                     "model - week mean": week["forecast"].mean() - observed_mean})
    return pd.DataFrame(rows).set_index("origin")


def horizon_table(results: list[BacktestResult], mask: pd.Series) -> pd.DataFrame:
    """MAE by forecast horizon (rows) for every method (columns)."""
    return error_by(results, "horizon", mask)
