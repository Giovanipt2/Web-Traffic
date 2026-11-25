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
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from .experiment import Split

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
LIGHT_BLUE, YELLOW = "#86b6ef", "#eda100"
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, GAP_GREY, PERIOD_GREY = "#e6e5e1", "#d9d8d3", "#f0efec"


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
    _thousands(ax.xaxis, [10 ** k for k in range(int(np.log10(data.max() * 12)) + 1)])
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
