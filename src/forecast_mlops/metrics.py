"""Quantile forecast metrics: pinball loss and calibration.

Forecast frames are wide: one row per item, origin and horizon, with the actual
and one column per quantile level (``q10``, ``q50``, ``q90``), plus ``scale``,
``total_units`` and ``band`` from ``item_history_stats``.
"""

from datetime import date

import polars as pl

ITEM = ["store_id", "item_id"]
TAUS = (0.1, 0.5, 0.9)


def q_col(tau: float) -> str:
    return f"q{round(tau * 100)}"


def pinball(actual: pl.Expr, pred: pl.Expr, tau: float) -> pl.Expr:
    """Pinball loss: under-prediction costs ``tau``, over-prediction ``1 - tau``."""
    error = actual - pred
    return pl.max_horizontal(tau * error, (tau - 1) * error)


def item_history_stats(active: pl.DataFrame, upto: date) -> pl.DataFrame:
    """Scale, weight and volume band per item, from weeks up to ``upto`` only.

    ``scale`` is the mean absolute week-to-week change in units. ``total_units``
    is the weight. ``band`` is a volume tercile of mean weekly units. ``active``
    must be sorted by item and week.
    """
    history = active.filter(pl.col("week_start") <= upto)
    stats = history.group_by(*ITEM).agg(
        scale=pl.col("units").diff().abs().mean(),
        mean_units=pl.col("units").mean(),
        total_units=pl.col("units").sum(),
    )
    low, high = (stats["mean_units"].quantile(q) for q in (1 / 3, 2 / 3))
    return stats.with_columns(
        band=pl.when(pl.col("mean_units") <= low)
        .then(pl.lit("low volume"))
        .when(pl.col("mean_units") <= high)
        .then(pl.lit("mid volume"))
        .otherwise(pl.lit("high volume"))
    ).drop("mean_units")


def evaluate(forecasts: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Headline and companion pinball metrics, grouped by the ``by`` columns.

    - ``wspl``: scaled loss per item, weighted by history units (headline).
    - ``spl``: the same, every item counted equally.
    - ``npl``: total loss divided by total units sold.
    Items whose scale is null (under two history weeks) or zero (flat history)
    cannot be scaled and are excluded; ``items_excluded`` counts them.
    """
    usable = forecasts.filter(pl.col("scale") > 0)
    loss = pl.mean_horizontal(
        [pinball(pl.col("actual"), pl.col(q_col(t)), t) for t in TAUS]
    )
    per_item = (
        usable.with_columns(loss=loss)
        .group_by(*by, *ITEM)
        .agg(
            loss=pl.col("loss").mean(),
            sum_loss=pl.col("loss").sum(),
            sum_actual=pl.col("actual").sum(),
            scale=pl.col("scale").first(),
            weight=pl.col("total_units").first(),
        )
        .with_columns(spl_item=pl.col("loss") / pl.col("scale"))
    )
    out = per_item.group_by(*by).agg(
        items=pl.len(),
        wspl=(pl.col("spl_item") * pl.col("weight")).sum() / pl.col("weight").sum(),
        spl=pl.col("spl_item").mean(),
        npl=pl.col("sum_loss").sum() / pl.col("sum_actual").sum(),
    )
    excluded = (
        forecasts.filter((pl.col("scale") <= 0) | pl.col("scale").is_null())
        .group_by(*by, *ITEM)
        .len()
        .group_by(*by)
        .agg(items_excluded=pl.len())
    )
    return out.join(excluded, on=by, how="left").fill_null(0).sort(*by)


def calibration(forecasts: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Share of actuals at or below each quantile, interval coverage and width.

    The first and last quantile levels form the interval. Width is divided by
    the item scale. Read the lower quantile with care for zero-inflated items.
    """
    usable = forecasts.filter(pl.col("scale") > 0)
    lo, hi = q_col(TAUS[0]), q_col(TAUS[-1])
    return (
        usable.group_by(*by)
        .agg(
            *[
                (pl.col("actual") <= pl.col(q_col(t)))
                .mean()
                .alias(f"at_or_below_{q_col(t)}")
                for t in TAUS
            ],
            (pl.col("actual") < pl.col(lo)).mean().alias(f"below_{lo}"),
            ((pl.col("actual") >= pl.col(lo)) & (pl.col("actual") <= pl.col(hi)))
            .mean()
            .alias("coverage"),
            ((pl.col(hi) - pl.col(lo)) / pl.col("scale")).mean().alias("width"),
        )
        .sort(*by)
    )
