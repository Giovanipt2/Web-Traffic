"""Figures of the notebook, with one shared, colour-blind-safe style.

Colours follow fixed roles: categorical slots in a fixed order (blue, orange, aqua,
violet), a single sequential blue ramp for magnitude, neutral greys for context
(gaps, evaluation periods, thresholds) and neutral ink for all text.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from .analysis import WEEKDAYS
from .experiment import Split

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
LIGHT_BLUE, YELLOW = "#86b6ef", "#eda100"
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, GAP_GREY, PERIOD_GREY = "#e6e5e1", "#d9d8d3", "#f0efec"
GAP_TINT, RED = "#fbd9cb", "#e34948"


def apply_style() -> None:
    """Set the matplotlib defaults shared by every figure of the notebook."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white",
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK_SECONDARY, "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY, "axes.edgecolor": GAP_GREY, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.2,
    })


def _thousands(axis, ticks: list[float] | None = None) -> None:
    """Format an axis with plain thousands separators (also on log scales).

    Args:
        axis: Matplotlib axis (``ax.xaxis`` or ``ax.yaxis``).
        ticks: Optional explicit tick positions; minor tick labels are removed.
    """
    if ticks is not None:
        axis.set_ticks(ticks)
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_minor_formatter(NullFormatter())


def _shade_runs(ax, mask: pd.Series, color: str, label: str | None = None) -> None:
    """Shade the x-spans where a boolean series is True (contiguous runs merged)."""
    values = mask.to_numpy()
    if not values.any():
        return
    index = mask.index
    step = index[1] - index[0] if len(index) > 1 else pd.Timedelta(days=1)
    starts = np.flatnonzero(values & ~np.r_[False, values[:-1]])
    ends = np.flatnonzero(values & ~np.r_[values[1:], False])
    for number, (start, end) in enumerate(zip(starts, ends)):
        ax.axvspan(index[start], index[end] + step, color=color, lw=0,
                   label=label if number == 0 else None, zorder=0)


def _mark_periods(ax, split: Split, y_text: float = 0.98) -> None:
    """Shade the validation and test periods and write their names at the top."""
    for name, (start, end) in list(split.periods().items())[1:]:
        ax.axvspan(start, end + pd.Timedelta(days=1), color=PERIOD_GREY, lw=0, zorder=0)
        ax.axvline(start, color=INK_MUTED, lw=0.8, ls=":", zorder=1)
        ax.text(start + (end - start) / 2, y_text, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=INK_SECONDARY)


def plot_coverage_calendar(hourly: pd.DataFrame, title: str = "Hourly coverage of the wp access logs") -> Figure:
    """Calendar of daily coverage: one row per event month, one cell per day.

    Each cell shows whether all 24 hours of the day have records (complete), only some
    (partial) or none (no records); dates that do not exist are left blank.

    Args:
        hourly: Hourly frame of one service with a ``has_events`` column.
        title: Figure title.
    """
    hours = hourly["has_events"].groupby(hourly.index.tz_localize(None).normalize()).sum()
    state = np.select([hours == 24, hours > 0], [2, 1], 0).astype(float)
    frame = pd.DataFrame({"month": hours.index.strftime("%Y-%m"), "day": hours.index.day, "state": state})
    grid = frame.pivot(index="month", columns="day", values="state").reindex(columns=range(1, 32))
    fig, ax = plt.subplots(figsize=(10, 0.22 * len(grid) + 1.3))
    cmap = ListedColormap([ORANGE, YELLOW, LIGHT_BLUE])
    ax.pcolormesh(np.arange(32) + 0.5, np.arange(len(grid) + 1), np.ma.masked_invalid(grid.to_numpy()),
                  cmap=cmap, vmin=-0.5, vmax=2.5, edgecolors="white", linewidth=1.2)
    ax.set_yticks(np.arange(len(grid)) + 0.5, grid.index, fontsize=7.5)
    ax.set_xticks(range(1, 32), range(1, 32), fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlabel("Day of month (event date, JST)")
    ax.set_title(title)
    handles = [Patch(color=LIGHT_BLUE, label="complete (24 h with records)"),
               Patch(color=YELLOW, label="partial (1-23 h)"), Patch(color=ORANGE, label="no records")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.5 / len(grid) - 0.04), ncol=3, fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_unusual_requests(summary: pd.DataFrame, total: int,
                          title: str = "Unusual records that still count as requests") -> Figure:
    """Horizontal bars of unusual request categories (log scale), labelled with count and share.

    Args:
        summary: ``unusual_summary`` table from ``archive.scan_request_details``.
        total: Total number of retained records (for the share labels).
        title: Figure title.
    """
    data = summary.loc[summary["records"] > 0, "records"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(data) + 1.1))
    ax.barh(data.index.str.replace("_", " "), data.to_numpy(), color=BLUE, height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.8, data.max() * 12)
    _thousands(ax.xaxis, [10 ** k for k in range(int(np.log10(data.max())) + 1)])
    ax.grid(axis="y", visible=False)
    for y, value in enumerate(data.to_numpy()):
        ax.text(value * 1.15, y, f"{value:,}  ({100 * value / total:.2g}%)", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel(f"Records (log scale) out of {total:,} retained records")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_hourly_overview(hourly: pd.DataFrame, title: str = "Hourly wp requests over the full event-date range") -> Figure:
    """Two stacked panels over the full history: all hourly requests and monitoring requests.

    Hours without records are left as gaps and shaded, so that unknown hours are never
    drawn as zeros.

    Args:
        hourly: Hourly frame of one service.
        title: Figure title.
    """
    index = hourly.index.tz_localize(None)
    missing = pd.Series(~hourly["has_events"].to_numpy(), index=index)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, height_ratios=[2, 1])
    panels = [("requests", "All requests / hour (log)", BLUE, True),
              ("monitor_requests", "Monitoring / hour", ORANGE, False)]
    for ax, (column, ylabel, color, log) in zip(axes, panels):
        _shade_runs(ax, missing, GAP_GREY, "hours without records")
        ax.plot(index, hourly[column].to_numpy(), color=color, lw=0.35)
        if log:
            ax.set_yscale("log")
        _thousands(ax.yaxis, [1, 10, 100, 1000] if log else None)
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axes[1].set_xlabel("Hour beginning (JST)")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_cleaning(flags: pd.DataFrame, model_frame: pd.DataFrame, max_ratio: float, split: Split,
                  title: str = "Daily wp requests: burst rule fitted on training, causal fill of missing days") -> Figure:
    """Daily raw counts with the causal cap, flagged days, filled days and the evaluation periods.

    Args:
        flags: Output of ``cleaning.apply_burst_rule``.
        model_frame: Output of ``cleaning.build_model_input``.
        max_ratio: Cap ratio of the fitted rule (``BurstRule.max_ratio``).
        split: Experiment split (validation and test are shaded).
        title: Figure title.
    """
    fig, ax = plt.subplots(figsize=(11, 4.6))
    _mark_periods(ax, split)
    ax.plot(flags.index, flags["raw"], color=BLUE, lw=1.0, label="raw daily requests (gaps = unusable days)")
    ax.plot(flags.index, flags["reference"] * max_ratio, color=INK_MUTED, lw=1.0, ls="--",
            label=f"cap = {max_ratio:.2f} x median of previous 28 observed days")
    filled = model_frame["model_input"].where(model_frame["filled"])
    ax.plot(filled.index, filled, color=AQUA, lw=1.4, marker="o", ms=3, label="causal fill (model input only)")
    bursts, lows = flags.loc[flags["is_burst"]], flags.loc[flags["is_low"]]
    ax.scatter(bursts.index, bursts["raw"], s=34, color=ORANGE, edgecolor="white", lw=1, zorder=3,
               label=f"flagged burst ({len(bursts)})")
    ax.scatter(lows.index, lows["raw"], s=34, color=VIOLET, edgecolor="white", lw=1, zorder=3,
               label=f"unusually low day ({len(lows)}, flagged only)")
    ax.set_yscale("log")
    _thousands(ax.yaxis, [2000, 3000, 5000, 10000, 20000, 50000])
    ax.set_ylabel("Requests per day (log scale)")
    ax.set_xlabel("Event date (JST)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Step 2 figures
# --------------------------------------------------------------------------- #
def _date_axis(ax) -> None:
    """Quarterly date ticks for multi-year daily axes."""
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))


def _mark_all_periods(ax, split: Split) -> None:
    """Label training and shade/label validation, test and the excluded partial week."""
    ax.text(split.train_start + (split.train_end - split.train_start) / 2, 0.98, "initial training",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK_SECONDARY)
    _mark_periods(ax, split)
    if split.excluded_start is not None:
        ax.axvspan(split.excluded_start, split.excluded_end + pd.Timedelta(days=1), facecolor="white",
                   hatch="////", edgecolor=INK_MUTED, lw=0.5, zorder=0)


def plot_daily_history(daily: pd.DataFrame, split: Split, column: str = "requests",
                       title: str = "Daily wp requests over the full event-date range") -> Figure:
    """Full-history daily plot with gaps visible and the evaluation periods marked.

    Args:
        daily: Daily frame with an ``observed`` mask.
        split: Experiment split.
        column: Count column to plot.
        title: Figure title.
    """
    fig, ax = plt.subplots(figsize=(11, 4.4))
    _shade_runs(ax, ~daily["observed"], GAP_TINT, "unusable day (gap kept as a break)")
    _mark_all_periods(ax, split)
    ax.plot(daily.index, daily[column], color=BLUE, lw=0.9, label="daily requests")
    median = daily[column].rolling(28, center=True, min_periods=14).median()
    ax.plot(median.index, median, color=INK, lw=1.4, label="28-day centred median")
    ax.set_yscale("log")
    _thousands(ax.yaxis, [2000, 3000, 5000, 10000, 20000, 50000])
    ax.set_ylabel("Requests per day (log scale)")
    ax.set_xlabel("Event date (JST); hatched = partial final week, excluded from the comparison")
    _date_axis(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=8.5)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_monthly_summary(monthly: pd.DataFrame, title: str = "Monthly wp traffic by event month") -> Figure:
    """Monthly totals (coloured by coverage) above the mean per observed day.

    Args:
        monthly: Output of ``analysis.monthly_summary``.
        title: Figure title.
    """
    x = monthly.index.to_timestamp()
    complete = monthly["observed_days"] == monthly["days_in_month"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    axes[0].bar(x, monthly["total_observed_days"], width=24, color=np.where(complete, BLUE, ORANGE))
    for xi, row in zip(x, monthly.itertuples()):
        if row.observed_days < row.days_in_month:
            axes[0].text(xi, row.total_observed_days, f"{row.observed_days}/{row.days_in_month}",
                         ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
    axes[0].legend(handles=[Patch(color=BLUE, label="all days of the month observed"),
                            Patch(color=ORANGE, label="incomplete month (label = observed/calendar days)")],
                   loc="upper left", fontsize=8)
    axes[0].set_ylabel("Total over observed days")
    axes[1].plot(x, monthly["mean_per_observed_day"], color=BLUE, marker="o", ms=4, lw=1.2)
    axes[1].set_ylabel("Mean per observed day")
    for ax in axes:
        _thousands(ax.yaxis)
    _date_axis(axes[1])
    axes[1].set_xlabel("Event month (JST)")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_rolling_level(rolling: pd.DataFrame, segments: pd.DataFrame, split: Split,
                       title: str = "Level and variability over time (28-day centred windows)") -> Figure:
    """Rolling median (level) and IQR / median (relative variability), with segment limits.

    Args:
        rolling: Output of ``analysis.rolling_level``.
        segments: Output of ``analysis.define_segments`` (boundaries drawn as dotted lines).
        split: Experiment split.
        title: Figure title.
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
    for ax, column, label in [(axes[0], "median", "Rolling median (requests/day)"),
                              (axes[1], "iqr_over_median", "Rolling IQR / median")]:
        _mark_periods(ax, split)
        for start in segments["start"].iloc[1:]:
            ax.axvline(start, color=INK_MUTED, lw=0.6, ls=":")
        ax.plot(rolling.index, rolling[column], color=BLUE, lw=1.3)
        ax.set_ylabel(label)
    _thousands(axes[0].yaxis)
    _date_axis(axes[1])
    axes[1].set_xlabel("Event date (JST); dotted lines = segment limits")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_weekday_heatmap(profile: pd.DataFrame, title: str = "Weekday profile per segment (day / mean of its week)") -> Figure:
    """Diverging heatmap of relative weekday profiles (1 = average day of the week).

    Args:
        profile: Output of ``analysis.weekday_profile`` (segments x weekdays).
        title: Figure title.
    """
    cmap = LinearSegmentedColormap.from_list("diverging", [BLUE, "#f0efec", RED])
    spread = max(0.15, float(np.nanmax(np.abs(profile.to_numpy() - 1))))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(profile) + 1.4))
    image = ax.imshow(profile.to_numpy(), cmap=cmap, vmin=1 - spread, vmax=1 + spread, aspect="auto")
    for (i, j), value in np.ndenumerate(profile.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(7), WEEKDAYS)
    ax.set_yticks(range(len(profile)), profile.index, fontsize=8.5)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="ratio to weekly mean")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_annual_profiles(annual: pd.DataFrame, observed_days: pd.DataFrame | None = None, min_days: int = 20,
                         title: str = "Mean requests per observed day, by calendar month and year") -> Figure:
    """One line per year over calendar months, to inspect a possible annual pattern.

    Args:
        annual: Output of ``analysis.annual_table`` (month x year).
        observed_days: Same layout with the number of observed days; months with fewer
            than ``min_days`` are drawn with hollow markers.
        min_days: Threshold for a well-observed month.
        title: Figure title.
    """
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    fig, ax = plt.subplots(figsize=(9, 4))
    for color, year in zip(colors, annual.columns):
        values = annual[year].dropna()
        ax.plot(values.index, values, color=color, marker="o", ms=4.5, lw=1.4, label=str(year))
        if observed_days is not None:
            weak = values.loc[observed_days[year].reindex(values.index) < min_days]
            ax.scatter(weak.index, weak, s=30, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
    if observed_days is not None:
        ax.scatter([], [], s=30, facecolor="white", edgecolor=INK_MUTED, label=f"< {min_days} observed days")
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    _thousands(ax.yaxis)
    ax.set_ylabel("Mean requests per observed day")
    ax.legend(loc="upper left", fontsize=8.5, ncol=5)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_monitoring_comparison(daily: pd.DataFrame, agents: pd.DataFrame, split: Split,
                               title: str = "Total traffic vs traffic excluding declared monitoring") -> Figure:
    """Daily totals with and without declared monitoring, and the monitoring agents per day.

    Args:
        daily: Daily frame (``requests`` and ``other_requests``).
        agents: Daily counts per agent (``archive.daily_agent_counts``) restricted to
            observed days, with columns ``uptimerobot``, ``elastic_heartbeat`` and
            ``blackbox_exporter``.
        split: Experiment split.
        title: Figure title.
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[1.6, 1])
    _mark_periods(axes[0], split)
    _mark_periods(axes[1], split)
    axes[0].plot(daily.index, daily["requests"], color=BLUE, lw=0.9, label="all requests")
    axes[0].plot(daily.index, daily["other_requests"], color=AQUA, lw=0.9,
                 label="excluding UptimeRobot / Elastic-Heartbeat")
    axes[0].set_yscale("log")
    _thousands(axes[0].yaxis, [2000, 3000, 5000, 10000, 20000, 50000])
    axes[0].set_ylabel("Requests per day (log)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=8.5)
    series = [("uptimerobot", "UptimeRobot (declared)", ORANGE, "-"),
              ("elastic_heartbeat", "Elastic-Heartbeat (declared)", VIOLET, "-"),
              ("blackbox_exporter", "Blackbox Exporter (not declared)", INK_MUTED, "--")]
    for column, label, color, style in series:
        axes[1].plot(agents.index, agents[column], color=color, lw=1.1, ls=style, label=label)
    axes[1].set_ylim(0, float(np.nanmax(agents[[c for c, *_ in series]].to_numpy())) * 1.35)
    _thousands(axes[1].yaxis)
    axes[1].set_ylabel("Monitoring requests per day")
    axes[1].legend(loc="upper left", fontsize=8, ncol=3)
    _date_axis(axes[1])
    axes[1].set_xlabel("Event date (JST)")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_episodes(hourly: pd.DataFrame, episodes: list[tuple[str, str, str]],
                  title: str = "Two contrasting episodes at hourly resolution") -> Figure:
    """Hourly components and response classes of several episodes, side by side.

    The top row shows all, monitoring and other requests per hour, with the daily total
    divided by 24 as a step line (what daily aggregation shows); the bottom row shows the
    share of each response class per hour.

    Args:
        hourly: Hourly frame.
        episodes: ``[(label, first day, last day), ...]`` with days as ``YYYY-MM-DD`` (JST).
        title: Figure title.
    """
    classes = [("status_2xx", "2xx", BLUE), ("status_3xx", "3xx", AQUA),
               ("status_4xx", "4xx", ORANGE), ("status_5xx", "5xx", VIOLET)]
    fig, axes = plt.subplots(2, len(episodes), figsize=(5.6 * len(episodes), 5.6), sharex="col",
                             height_ratios=[1.5, 1], squeeze=False)
    for col, (label, start, end) in enumerate(episodes):
        window = hourly.loc[start:end]
        index = window.index.tz_localize(None)
        top, bottom = axes[0, col], axes[1, col]
        daily_mean = window["requests"].groupby(index.normalize()).transform("sum") / 24
        top.plot(index, window["requests"], color=BLUE, lw=1.1, label="all requests")
        top.plot(index, window["other_requests"], color=AQUA, lw=1.0, label="excluding declared monitoring")
        top.plot(index, window["monitor_requests"], color=ORANGE, lw=1.0, label="declared monitoring")
        top.step(index, daily_mean, where="post", color=INK, lw=1.2, ls="--", label="daily total / 24")
        _thousands(top.yaxis)
        top.set_title(label, fontsize=10)
        shares = [window[c].to_numpy() / window["requests"].to_numpy() * 100 for c, _, _ in classes]
        bottom.stackplot(index, *shares, colors=[c for _, _, c in classes], labels=[n for _, n, _ in classes],
                         edgecolor="white", linewidth=0.3)
        bottom.set_ylim(0, 100)
        bottom.xaxis.set_major_locator(mdates.DayLocator())
        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b"))
        if col == 0:
            top.set_ylabel("Requests per hour")
            bottom.set_ylabel("Response class (% of hour)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    handles = axes[0, 0].get_legend_handles_labels()[0] + axes[1, 0].get_legend_handles_labels()[0]
    labels = axes[0, 0].get_legend_handles_labels()[1] + [f"{n} share" for _, n, _ in classes]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=8, fontsize=8)
    return fig


def plot_diurnal_heatmap(hourly: pd.DataFrame, end: pd.Timestamp, column: str = "other_requests",
                         title: str = "Mean requests per hour by weekday and hour (training period)") -> Figure:
    """Weekday x hour-of-day heatmap of mean hourly counts up to ``end``.

    Args:
        hourly: Hourly frame.
        end: Last day included (end of training).
        column: Hourly count column.
        title: Figure title.
    """
    window = hourly.loc[: (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M")].iloc[:-1]
    table = window[column].groupby([window.index.day_of_week, window.index.hour]).mean().unstack()
    cmap = LinearSegmentedColormap.from_list("sequential", ["#eef5fd", LIGHT_BLUE, BLUE, "#104281"])
    fig, ax = plt.subplots(figsize=(11, 3.2))
    image = ax.imshow(table.to_numpy(), cmap=cmap, aspect="auto")
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(24), [f"{h:02d}" for h in range(24)], fontsize=8)
    ax.set_xlabel("Hour of day (JST)")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="mean requests per hour")
    ax.set_title(title)
    fig.tight_layout()
    return fig
