"""Load forecasting data from the source named in the config file."""

import tomllib
from pathlib import Path

import polars as pl

ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _load_m5(settings: dict) -> pl.LazyFrame:
    """Return one row per item, store and day, with calendar and price columns.

    Rows are sorted by store, item and date, because lag features depend on row
    order. ``sell_price`` is null when the item had no price in that store that
    week.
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

    return (
        daily_sales.join(calendar, on="d", how="left")
        .join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .drop("d", "wm_yr_wk")
        .sort("store_id", "item_id", "date")
    )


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
