"""Load forecasting data from the source named in the config file."""

import tomllib
from pathlib import Path

import polars as pl

ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
STATIC_COLUMNS = ["dept_id", "cat_id"]  # fixed per item, kept on every weekly row


DAYS_PER_WEEK = 7


def aggregate_weekly(daily: pl.LazyFrame) -> pl.LazyFrame:
    """Collapse daily rows to one row per store, item and week.

    A week is an M5 ``wm_yr_wk`` (Saturday to Friday). Weeks with fewer than
    seven days are dropped, because the last M5 week is cut short and its
    units would look artificially low. Rows are sorted by store, item and week,
    because lag features depend on row order.

    ``units`` is summed. ``sell_price`` is constant within a week, so the first
    value is taken (null if the item had no price). ``event_days`` counts days
    with any event, and the ``snap_*`` columns count SNAP days in the week.
    The department and category (``STATIC_COLUMNS``) never change for an item,
    so the first value is kept.
    """
    return (
        daily.group_by("store_id", "item_id", "wm_yr_wk")
        .agg(
            pl.col("date").min().alias("week_start"),
            pl.len().alias("n_days"),
            pl.col("units").sum().cast(pl.Int32),
            pl.col("sell_price").first(),
            pl.col(STATIC_COLUMNS).first(),
            (
                pl.col("event_name_1").is_not_null()
                | pl.col("event_name_2").is_not_null()
            )
            .sum()
            .cast(pl.Int8)
            .alias("event_days"),
            pl.col("snap_CA", "snap_TX", "snap_WI").sum(),
        )
        .filter(pl.col("n_days") == DAYS_PER_WEEK)
        .drop("n_days")
        .sort("store_id", "item_id", "week_start")
    )


def _load_m5(settings: dict) -> pl.LazyFrame:
    """Return one row per store, item and week, with calendar and price columns.

    ``sell_price`` is null when the item had no price in that store that week.
    """
    path = Path(settings["path"])
    stores = settings["stores"]

    sales = pl.scan_csv(path / "sales_train_evaluation.csv").drop("id")
    prices = pl.scan_csv(
        path / "sell_prices.csv",
        schema_overrides={"wm_yr_wk": pl.Int32, "sell_price": pl.Float32},
    )
    calendar = pl.scan_csv(path / "calendar.csv", try_parse_dates=True).select(
        "d",
        "date",
        pl.col("wm_yr_wk").cast(pl.Int32),
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        pl.col("snap_CA", "snap_TX", "snap_WI").cast(pl.Int8),
    )

    if stores:
        known = sales.select(pl.col("store_id").unique()).collect()["store_id"]
        unknown = sorted(set(stores) - set(known))
        if unknown:
            raise ValueError(f"Unknown stores {unknown}. Choose from: {sorted(known)}")
        sales = sales.filter(pl.col("store_id").is_in(stores))
        prices = prices.filter(pl.col("store_id").is_in(stores))

    daily_sales = (
        sales.with_columns(pl.col(ID_COLUMNS).cast(pl.Categorical))
        .unpivot(index=ID_COLUMNS, variable_name="d", value_name="units")
        .with_columns(pl.col("units").cast(pl.Int16))
    )
    prices = prices.with_columns(pl.col("store_id", "item_id").cast(pl.Categorical))

    daily = (
        daily_sales.join(calendar, on="d", how="left")
        .join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .drop("d")
    )
    return aggregate_weekly(daily)


def _load_remote(settings: dict) -> pl.LazyFrame:
    raise NotImplementedError("The remote data source is not implemented yet.")


SOURCES = {
    "m5": _load_m5,
    "remote": _load_remote,
}


def load_data(config_path: Path = Path("config.toml")) -> pl.LazyFrame:
    """Load data from the source selected by ``[data] source`` in the config."""
    data_config = tomllib.loads(config_path.read_text())["data"]
    source = data_config["source"]
    if source not in SOURCES:
        raise ValueError(
            f"Unknown data source {source!r}. Choose from: {list(SOURCES)}"
        )
    return SOURCES[source](data_config.get(source, {}))
