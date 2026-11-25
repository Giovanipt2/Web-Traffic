"""Chronological split of the forecasting experiment (defined in Step 3, used from Step 1).

The last 16 complete Monday-to-Sunday weeks of the event-date range are split into
8 validation and 8 test weeks; every earlier day is initial training; a partial final
week stays outside the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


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
    test_end = last_day - pd.Timedelta(days=(last_day.dayofweek + 1) % 7)  # last Sunday <= last_day
    test_start = test_end - pd.Timedelta(weeks=n_test_weeks) + pd.Timedelta(days=1)
    val_start = test_start - pd.Timedelta(weeks=n_val_weeks)
    if val_start <= first_day:
        raise ValueError("The event-date range is too short for the requested evaluation weeks")
    excluded = (test_end + pd.Timedelta(days=1), last_day) if last_day > test_end else (None, None)
    return Split(train_start=first_day, train_end=val_start - pd.Timedelta(days=1),
                 val_start=val_start, val_end=test_start - pd.Timedelta(days=1),
                 test_start=test_start, test_end=test_end,
                 excluded_start=excluded[0], excluded_end=excluded[1])
