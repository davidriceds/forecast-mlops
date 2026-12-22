"""Keep the hold-out weeks out of EDA, tuning and backtests."""

import tomllib
from datetime import date
from pathlib import Path

import polars as pl


def holdout_start(config_path: Path = Path("config.toml")) -> date:
    """First week of the hold-out, from ``[split] holdout_start`` in the config."""
    return tomllib.loads(config_path.read_text())["split"]["holdout_start"]


def training_period(weekly: pl.LazyFrame, start: date) -> pl.LazyFrame:
    """Keep only weeks that start before the hold-out.

    Rows keep their order, so lag features that rely on it are unaffected.
    """
    return weekly.filter(pl.col("week_start") < start)
