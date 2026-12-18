"""Analysis and forecasting of CDSL WordPress web traffic (StatAvancé 9.3 mini project).

Modules:
    config: Paths and constants (data folder, JST time zone, studied service).
    archive: Archive inventory, audit tables and request-level checks (Step 1, Q1-Q3).
    series: Hourly and daily request series and consistency checks (Step 1, Q4).
    cleaning: Training-based treatment of missing days and large counts (Step 1, Q5).
    analysis: Monthly summaries, segments, weekday/annual structure, monitoring (Step 2, Q6-Q8).
    experiment: Chronological split, weekly expanding-window backtest and scoring (Step 3, Q9-Q10).
    diagnostics: Training diagnostics: transformation, ACF/PACF, STL, stationarity (Step 3, Q11).
    baselines: Persistence and weekly seasonal naive with causal fallback (Step 3, Q12).
    models: ETS and (S)ARIMA forecasters on log counts, residual diagnostics (Step 4, Q13-Q14).
    evaluation: Final test table, weekly improvement and paired test (Step 5, Q15-Q16).
    neural: Small GRU forecaster for the optional neural extension (Step 5).
    plots: Figures of the notebook with a shared colour-blind-safe style.
"""


def main() -> None:
    """Console entry point declared in ``pyproject.toml``."""
    print("Hello from web-traffic!")
