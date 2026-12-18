# Analyse and forecast web traffic from raw access logs

End-to-end time-series project: from 4.8 million raw WordPress access-log lines to an audited daily series, a full-history analysis and a leakage-free comparison of forecasting methods (baselines, exponential smoothing, SARIMA and a small recurrent network).

*Course project for StatAvancé 9.3 (Advanced Statistics and Probability), IMT Mines Alès, November–December 2026. Individual work.*

## Highlights

- **Data engineering and audit.** 35 monthly backup folders → 953 log files → 4,779,893 requests, with 0 parsing failures. Gaps are traced to missing backups (8.4 % of hours), and frozen file copies are detected by hashing.
- **Full-history analysis.** About 39 % of requests come from declared bots and 13 % from monitoring. A weak weekly pattern (weekends 10–15 % lower) sits on top of frequent level shifts. Hourly episodes separate a crawler burst from a login brute-force attack.
- **Rigorous experiment.** 16 weekly origins (8 validation, 8 test) with an expanding window and a weekly refit. Preprocessing is verified to be causal at every origin, and every method is scored on the same observed days.
- **Result.** Exponential smoothing on log counts, ETS(A,N,N), which is exactly equivalent to ARIMA(0,1,1), reaches a test **MAE of 829 requests/day vs 1,027 for persistence (−19 %)**. Richer seasonal SARIMA models and a GRU do not beat it.
- **Honest interpretation.** The gain is concentrated in two of the eight test weeks (Wilcoxon p = 0.074). The analysis explains why: smoothing helps after an atypical day, and hurts after an abrupt level shift.

## Contents

| Part | Topic | Methods and libraries |
|---|---|---|
| [Step 1](web_traffic.ipynb) | Archive audit, event-time series, missing data, burst rule | pandas, hashing, robust z-scores (MAD) |
| [Step 2](web_traffic.ipynb) | Level, variability, weekday and annual structure, monitoring traffic, hourly episodes | pandas, scipy (Kruskal–Wallis), matplotlib |
| [Step 3](web_traffic.ipynb) | Chronological split, backtest engine, ACF/PACF, STL, ADF/KPSS, baselines | statsmodels |
| [Step 4](web_traffic.ipynb) | Exponential smoothing and (S)ARIMA candidates, residual diagnostics (Ljung–Box) | statsmodels (ETSModel, SARIMAX) |
| [Step 5](web_traffic.ipynb) | Test comparison (MAE, RMSE, N, timing), weekly consistency, GRU extension | scipy, PyTorch, scikit-learn |

## Project walkthrough

### 1. From raw logs to a trustworthy series
Each daily backup folder holds the logs of the **previous** day, so all dates come from the timestamps inside the records (JST), never from folder names. An hour without records is treated as *unknown*, not zero, and a day is usable only when all 24 hours are known (952 of 1,039 days).

![Hourly coverage calendar](figures/01_coverage_calendar.png)

### 2. What the traffic looks like
The level moves between roughly 3,000 and 10,000 requests/day, with plateaus that last weeks and bursts up to 72,098 requests/day. Monitoring is administratively stepped (UptimeRobot at 24, 48, 0 and then 12 requests/hour). A new monitor (Elastic-Heartbeat) appears only in the evaluation period. The target was chosen on training evidence only: the daily total.

![Daily history](figures/02_daily_history.png)
![Hourly episodes](figures/04_hourly_episodes.png)

### 3. Experiment design and diagnostics
Every Monday at 00:00 JST each method is refitted on all earlier days and forecasts Monday–Sunday. On training, the log series is not stationary around one level: ADF and KPSS disagree, and they agree after one difference. The weekly seasonality is weak (STL seasonal strength 0.18).

![ACF and PACF](figures/05_acf_pacf_training.png)

### 4–5. Models and results
Test set: 8 weeks, N = 53 observed days, the same days for every method.

| Method | Role | Validation MAE | Test MAE | Test RMSE |
|---|---|---:|---:|---:|
| ETS(A,N,N) on log counts | selected | 990 | **829** | **1,108** |
| ARIMA(0,1,1) on log counts | selected (equivalent to SES) | 990 | 829 | 1,108 |
| GRU (8 hidden units, 327 parameters) | neural extension | 1,030 | 836 | 1,112 |
| SARIMA(0,1,1)(1,0,1)₇ | supplementary seasonal reference | 1,048 | 870 | 1,112 |
| Persistence | baseline | 1,282 | 1,027 | 1,344 |
| Weekly seasonal naive | baseline | 1,423 | 1,118 | 1,398 |

![Test MAE by week and horizon](figures/06_test_mae_week_horizon.png)
![Successful and difficult test weeks](figures/07_test_forecast_weeks.png)

## Tech stack

Python 3.12 · pandas · NumPy · statsmodels · SciPy · scikit-learn · PyTorch · Matplotlib · Jupyter · uv

## Installation and usage

```bash
git clone https://github.com/Giovanipt2/Web-Traffic.git && cd Web-Traffic
uv sync
# place the 35 monthly folders (202304 ... 202602) of the CDSL archive in data/
uv run --with jupyter jupyter lab web_traffic.ipynb   # then "Restart & Run All" (~3 min)
```

The notebook is self-contained: its "Helper code" section holds all project functions. It runs the course-provided `cdsl_demo/prepare_data.py` automatically if `outputs/` is missing. Data source: [CDSL Website Access Logs](https://github.com/cdsl-research/website-access-logs-public).

## Repository structure

```text
web_traffic.ipynb            # the report: code, figures, answers and discussion (runs on its own)
src/web_traffic/             # documented source of the helper code (one module per topic)
tools/sync_notebook_helpers.py   # copies src/web_traffic into the notebook's "Helper code" section
cdsl_demo/                   # preparation and demo scripts provided by the course
figures/                     # key figures exported from the notebook
data/, outputs/              # raw logs and preparation outputs (not versioned)
```

## Author and acknowledgements

Giovani Mambrim Leme, IMT Mines Alès. Coursework for StatAvancé 9.3. The assignment, the dataset preparation scripts in `cdsl_demo/` and the dataset come from the course and from the Cloud and Distributed Systems Laboratory (CDSL); the analysis, modelling code and conclusions are my own work.
