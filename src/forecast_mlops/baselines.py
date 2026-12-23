"""Simple baselines that every model has to beat."""

import polars as pl

from forecast_mlops.metrics import ITEM, TAUS, q_col

HORIZONS = (1, 2, 3, 4)


def trailing_quantile_forecasts(
    active: pl.DataFrame, window: int, taus: tuple[float, ...] = TAUS
) -> pl.DataFrame:
    """Empirical quantiles of each item's last ``window`` weeks, origin included.

    Uses only weeks up to and including the origin, so it cannot leak. The same
    quantiles are used for every horizon. ``active`` must be sorted by item
    and week.
    """
    return active.with_columns(
        [
            pl.col("units")
            .cast(pl.Float64)
            .rolling_quantile(
                t, interpolation="linear", window_size=window, min_samples=1
            )
            .over(ITEM)
            .alias(q_col(t))
            for t in taus
        ]
    )


def naive_forecasts(
    active: pl.DataFrame, taus: tuple[float, ...] = TAUS
) -> pl.DataFrame:
    """Last observed week as every quantile: a point forecast with no spread."""
    return active.with_columns(
        [pl.col("units").cast(pl.Float64).alias(q_col(t)) for t in taus]
    )


def at_horizons(
    forecasts: pl.DataFrame, horizons: tuple[int, ...] = HORIZONS
) -> pl.DataFrame:
    """One row per origin and horizon, with the actual units ``h`` weeks later.

    ``week_start`` stays the origin. Rows whose target week is not available
    are dropped.
    """
    parts = [
        forecasts.with_columns(
            h=pl.lit(h),
            actual=pl.col("units").shift(-h).over(ITEM),
            target_week=pl.col("week_start").shift(-h).over(ITEM),
        )
        for h in horizons
    ]
    return pl.concat(parts).drop_nulls("actual")
