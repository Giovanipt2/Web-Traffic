"""Treatment of missing days and large counts (Step 1, question 5).

Rules are estimated on the training period only and then applied unchanged to the
whole series. Every step is causal (it uses only earlier days), so the same corrected
series can serve as model input at any forecast origin without look-ahead.
The raw counts and the original observation mask are always kept: forecasts are
scored against the raw observed values only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BurstRule:
    """Robust rule flagging unusually large daily counts.

    A day is a burst when the robust z-score of ``log(y_t / reference_t)`` exceeds
    ``z_threshold``, where ``reference_t`` is the median of the previous ``window``
    observed days and the z-score uses the training median (``center``) and the scaled
    median absolute deviation (``scale``) of the log ratios.
    """

    window: int
    z_threshold: float
    center: float
    scale: float
    fitted_until: pd.Timestamp

    @property
    def max_ratio(self) -> float:
        """Largest ratio to the reference that is not flagged (used as the cap)."""
        return float(np.exp(self.center + self.z_threshold * self.scale))


def trailing_reference(y: pd.Series, window: int = 28, min_periods: int = 7) -> pd.Series:
    """Median of the previous ``window`` observed values (strictly before each day).

    Missing days are skipped, so the reference survives long gaps.

    Args:
        y: Daily series with NaN for unusable days.
        window: Number of previous observed days used.
        min_periods: Minimum number of observed days required.
    """
    observed = y.dropna()
    reference = observed.rolling(window, min_periods=min_periods).median().shift(1)
    return reference.reindex(y.index).ffill()


def robust_z(y: pd.Series, reference: pd.Series, center: float, scale: float) -> pd.Series:
    """Robust z-score of the log ratio between ``y`` and its reference."""
    return (np.log(y / reference) - center) / scale


def fit_burst_rule(y: pd.Series, train_end: pd.Timestamp, window: int = 28,
                   z_threshold: float = 3.5) -> BurstRule:
    """Estimate the burst rule on the training period only.

    Args:
        y: Daily raw counts (NaN when unusable).
        train_end: Last training day (inclusive).
        window: Length of the trailing reference, in observed days.
        z_threshold: Robust z-score above which a day is a burst (3.5 is the usual
            modified z-score cut-off of Iglewicz and Hoaglin).

    Returns:
        The fitted :class:`BurstRule`.
    """
    log_ratio = np.log(y / trailing_reference(y, window)).loc[:train_end].dropna()
    center = float(log_ratio.median())
    scale = float(1.4826 * (log_ratio - center).abs().median())
    return BurstRule(window=window, z_threshold=z_threshold, center=center, scale=scale,
                     fitted_until=pd.Timestamp(train_end))


def apply_burst_rule(y: pd.Series, rule: BurstRule) -> pd.DataFrame:
    """Flag and cap large counts with a fitted rule.

    Args:
        y: Daily raw counts (NaN when unusable).
        rule: Output of :func:`fit_burst_rule`.

    Returns:
        Frame with the raw value, causal reference, robust z-score, ``is_burst`` /
        ``is_low`` flags and ``capped`` (raw value limited to ``reference * max_ratio``).
    """
    reference = trailing_reference(y, rule.window)
    z = robust_z(y, reference, rule.center, rule.scale)
    is_burst = z > rule.z_threshold
    capped = y.where(~is_burst, reference * rule.max_ratio)
    return pd.DataFrame({"raw": y, "reference": reference, "z": z, "is_burst": is_burst,
                         "is_low": z < -rule.z_threshold, "capped": capped})


def causal_fill(y: pd.Series, season: int = 7) -> pd.Series:
    """Fill missing days using only earlier values.

    A missing day takes the (already filled) value of the same weekday one season
    earlier; if that is unavailable, the last available value. Leading missing values
    are left as NaN.

    Args:
        y: Daily series with NaN for unusable days.
        season: Seasonal period in days.
    """
    values = y.to_numpy(dtype=float).copy()
    for t in range(len(values)):
        if np.isnan(values[t]) and t > 0:
            seasonal = values[t - season] if t >= season else np.nan
            values[t] = seasonal if not np.isnan(seasonal) else values[t - 1]
    return pd.Series(values, index=y.index, name=y.name)


def build_model_input(daily: pd.DataFrame, column: str, rule: BurstRule, season: int = 7) -> pd.DataFrame:
    """Assemble the raw target, its masks and the corrected model-input series.

    Args:
        daily: Daily frame (see ``series.load_daily``).
        column: Count column used as target (e.g. ``requests``).
        rule: Burst rule fitted on the training period.
        season: Seasonal period used by :func:`causal_fill`.

    Returns:
        Frame with ``raw`` (uncorrected), ``observed`` (original mask), ``is_burst``,
        ``capped`` and ``model_input`` (capped then causally filled). Scoring must use
        ``raw`` where ``observed`` is True; ``model_input`` is only fed to the models.
    """
    flagged = apply_burst_rule(daily[column], rule)
    frame = pd.DataFrame({"raw": daily[column], "observed": daily[column].notna(),
                          "is_burst": flagged["is_burst"], "capped": flagged["capped"]})
    frame["filled"] = frame["observed"].eq(False)
    frame["model_input"] = causal_fill(frame["capped"], season)
    return frame


def check_causality(daily: pd.DataFrame, column: str, rule: BurstRule,
                    origins: pd.DatetimeIndex) -> pd.DataFrame:
    """Verify that the model input never depends on days after a forecast origin.

    For each origin the model input is rebuilt from the history before the origin only
    and compared with the model input built once on the whole series. Identical values
    (zero difference) prove that capping and filling are causal.

    Args:
        daily: Daily frame.
        column: Target column.
        rule: Burst rule fitted on the training period.
        origins: Forecast origins.

    Returns:
        One row per origin with the number of history days compared and the maximum
        absolute difference between both versions.
    """
    full = build_model_input(daily, column, rule)["model_input"]
    rows = []
    for origin in origins:
        past = daily.loc[: origin - pd.Timedelta(days=1)]
        rebuilt = build_model_input(past, column, rule)["model_input"]
        difference = (rebuilt - full.loc[rebuilt.index]).abs().max()
        rows.append({"origin": origin.date(), "history_days": len(rebuilt), "max_abs_difference": float(difference)})
    return pd.DataFrame(rows)
