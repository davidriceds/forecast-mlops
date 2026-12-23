"""Integrity checks for the weekly data frame.

Each check counts violations, so zero means it passed. The same function is
meant to serve as the input check in monitoring later.
"""

from datetime import timedelta

import polars as pl

KEYS = ["store_id", "item_id", "week_start"]
ITEM = ["store_id", "item_id"]
REQUIRED = [*KEYS, "units", "sell_price"]


def validate_weekly(weekly: pl.DataFrame) -> dict[str, int]:
    """Return the number of violations for each check (0 means it passed).

    ``sell_price`` may be null before an item's first price week (not yet on
    sale), but not afterwards, and no units may sell in a week without a price.
    """
    missing = [c for c in REQUIRED if c not in weekly.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    ordered = weekly.sort(KEYS)
    first_price_week = (
        pl.col("week_start").filter(pl.col("sell_price").is_not_null()).min().over(ITEM)
    )
    week_gap = (pl.col("week_start") - pl.col("week_start").shift(1)).over(ITEM)
    rows_per_item = ordered.group_by(ITEM).len()["len"]

    return {
        "duplicate_rows": weekly.height - weekly.select(KEYS).unique().height,
        "null_units": weekly["units"].null_count(),
        "negative_units": int((weekly["units"] < 0).sum()),
        "non_positive_price": int((weekly["sell_price"] <= 0).sum()),
        "weeks_not_seven_days_apart": ordered.filter(
            week_gap.is_not_null() & (week_gap != timedelta(days=7))
        ).height,
        "items_with_different_week_counts": int(
            (rows_per_item != rows_per_item.max()).sum()
        ),
        "units_sold_without_price": weekly.filter(
            pl.col("sell_price").is_null() & (pl.col("units") > 0)
        ).height,
        "price_missing_after_launch": ordered.filter(
            pl.col("sell_price").is_null() & (pl.col("week_start") > first_price_week)
        ).height,
    }
