"""Features derived from the week alone, so they work for future weeks too."""

from collections.abc import Callable
from datetime import date, timedelta

import polars as pl

DAYS_PER_WEEK = 7
MAX_WEEKS_AWAY = 8
YEARS = range(1990, 2101)


def black_friday(year: int) -> date:
    """The day after US Thanksgiving, the fourth Thursday of November."""
    first = date(year, 11, 1)
    first_thursday = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thursday + timedelta(weeks=3, days=1)


def christmas(year: int) -> date:
    return date(year, 12, 25)


def easter(year: int) -> date:
    """Easter Sunday, by the anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


EVENTS: dict[str, Callable[[int], date]] = {
    "black_friday": black_friday,
    "christmas": christmas,
    "easter": easter,
}


def _days_to_nearest(week_start: pl.Expr, event: Callable[[int], date]) -> pl.Expr:
    """Days from the week start to the nearest occurrence of the event.

    The nearest one may fall in the year before or after the week's own year
    (a week in early January is close to last Christmas), so all three are
    tried and the closest wins. Negative means the event has already passed.
    """
    year = week_start.dt.year()
    dates = {y: event(y) for y in YEARS}
    candidates = [
        (year + shift).replace_strict(dates, return_dtype=pl.Date) - week_start
        for shift in (-1, 0, 1)
    ]
    days = [c.dt.total_days() for c in candidates]
    return pl.coalesce(
        pl.when(days[0].abs() <= pl.min_horizontal(days[1].abs(), days[2].abs()))
        .then(days[0])
        .when(days[1].abs() <= days[2].abs())
        .then(days[1]),
        days[2],
    )


def add_calendar_features(weekly: pl.LazyFrame) -> pl.LazyFrame:
    """Add ``<event>_in_week`` and ``weeks_to_<event>`` for each calendar event.

    ``weeks_to_<event>`` is signed (negative once the event has passed),
    measured to the nearest occurrence and clipped to +/- ``MAX_WEEKS_AWAY``.
    It is 0 when the event falls inside the week starting at ``week_start``.
    """
    features = []
    for name, event in EVENTS.items():
        days = _days_to_nearest(pl.col("week_start"), event)
        weeks = days // DAYS_PER_WEEK
        features += [
            weeks.eq(0).cast(pl.Int8).alias(f"{name}_in_week"),
            weeks.clip(-MAX_WEEKS_AWAY, MAX_WEEKS_AWAY)
            .cast(pl.Int8)
            .alias(f"weeks_to_{name}"),
        ]
    return weekly.with_columns(features)
