"""EDA 2: price, event and SNAP features, training period only.

Charts go to eda_output/ (git-ignored). Only summary numbers are printed.
Run: uv run python eda/feature_checks.py
"""

from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import seaborn as sns  # noqa: E402

from forecast_mlops.data_loader import load_data  # noqa: E402
from forecast_mlops.features import EVENTS, add_calendar_features  # noqa: E402
from forecast_mlops.split import holdout_start, training_period  # noqa: E402

OUT = Path("eda_output")
ITEM = ["store_id", "item_id"]
REGULAR_WINDOW = 13  # regular price = highest price in the previous 13 weeks
DISCOUNT_MIN = 0.05  # a week counts as discounted at 5% off regular or more
REVERT_WEEKS = 8  # a cut is temporary if the old price returns within 8 weeks


def price_availability(weekly: pl.DataFrame) -> None:
    df = weekly.with_columns(
        first_price_week=pl.col("week_start")
        .filter(pl.col("sell_price").is_not_null())
        .min()
        .over(ITEM)
    ).with_columns(
        null_price=pl.col("sell_price").is_null(),
        pre_launch=pl.col("sell_price").is_null()
        & (
            pl.col("first_price_week").is_null()
            | (pl.col("week_start") < pl.col("first_price_week"))
        ),
    )
    n = df.height
    nulls = df["null_price"].sum()
    pre = df["pre_launch"].sum()
    print(f"item-weeks: {n}; null price: {nulls / n:.1%}")
    print(f"  of null prices, before the item's first price week: {pre / nulls:.1%}")
    gaps = df.filter(pl.col("null_price") & ~pl.col("pre_launch"))
    print(f"  null prices after launch (gaps): {gaps.height}")
    print(f"  items with at least one gap: {gaps.select(ITEM).unique().height}")
    zero_before = df.filter(pl.col("pre_launch"))["units"].sum()
    print(f"  units sold in pre-launch weeks: {zero_before}")
    gap_units = gaps["units"].sum()
    print(f"  units sold in post-launch null-price weeks: {gap_units}")


def discounts(weekly: pl.DataFrame) -> pl.DataFrame:
    priced = weekly.with_columns(
        regular=pl.col("sell_price")
        .shift(1)
        .rolling_max(window_size=REGULAR_WINDOW, min_samples=1)
        .over(ITEM)
    ).filter(pl.col("sell_price").is_not_null() & pl.col("regular").is_not_null())
    priced = priced.with_columns(depth=1 - pl.col("sell_price") / pl.col("regular"))
    n = priced.height
    below = priced.filter(pl.col("depth") > 0)
    print(f"\npriced item-weeks with a reference price: {n}")
    print(f"  price below regular: {below.height / n:.1%}")
    print(f"  price above regular: {priced.filter(pl.col('depth') < 0).height / n:.1%}")
    q = below["depth"].quantile
    print(
        "  depth when below regular, quantiles 25/50/75/95:",
        *(f"{q(p):.1%}" for p in (0.25, 0.5, 0.75, 0.95)),
    )
    deep = priced.filter(pl.col("depth") >= DISCOUNT_MIN)
    print(
        f"  discounted (>= {DISCOUNT_MIN:.0%} off): {deep.height / n:.1%} of item-weeks"
    )
    ever = deep.select(ITEM).unique().height
    items = priced.select(ITEM).unique().height
    print(f"  items ever discounted: {ever} of {items}")
    per_item = (
        priced.group_by(ITEM)
        .agg(share=(pl.col("depth") >= DISCOUNT_MIN).mean())
        .filter(pl.col("share") > 0)["share"]
    )
    print(
        "  among those, share of weeks discounted, quantiles 25/50/75:",
        *(f"{per_item.quantile(p):.1%}" for p in (0.25, 0.5, 0.75)),
    )
    return priced


def price_cuts(weekly: pl.DataFrame) -> None:
    """Are price cuts temporary promotions or permanent changes?"""
    price = pl.col("sell_price")
    last = weekly["week_start"].max()
    cutoff = last - timedelta(weeks=REVERT_WEEKS)  # later cuts cannot be judged
    df = weekly.filter(price.is_not_null()).with_columns(
        prev=price.shift(1).over(ITEM),
        later_max=pl.max_horizontal(
            *[price.shift(-k).over(ITEM) for k in range(1, REVERT_WEEKS + 1)]
        ),
    )
    old = pl.col("prev")
    cuts = df.filter(
        (price <= old * (1 - DISCOUNT_MIN)) & (pl.col("week_start") <= cutoff)
    )
    back = cuts.filter(pl.col("later_max") >= old * 0.99)
    rises = df.filter(
        (price >= old * (1 + DISCOUNT_MIN)) & (pl.col("week_start") <= cutoff)
    )
    print(f"\nweek-on-week price cuts of >= {DISCOUNT_MIN:.0%}: {cuts.height}")
    print(
        f"  old price back within {REVERT_WEEKS} weeks: {back.height / cuts.height:.1%}"
    )
    print(f"  week-on-week price rises of >= {DISCOUNT_MIN:.0%}: {rises.height}")
    print(
        f"  items with a cut: {cuts.select(ITEM).unique().height}; "
        f"with a temporary cut: {back.select(ITEM).unique().height}"
    )


def calendar_rates(weekly: pl.DataFrame) -> None:
    weeks = weekly.select("week_start", "event_days", "snap_CA").unique()
    n = weeks.height
    print(f"\ndistinct weeks: {n}")
    print(f"  weeks with any event day: {(weeks['event_days'] > 0).mean():.1%}")
    print("  SNAP (CA) days per week, share of weeks:")
    for row in weeks.group_by("snap_CA").len().sort("snap_CA").iter_rows():
        print(f"    {row[0]} days: {row[1] / n:.1%}")
    flags = add_calendar_features(weeks.select("week_start").lazy()).collect()
    print("  weeks containing each annual event (training period):")
    for name in EVENTS:
        print(f"    {name}: {flags[f'{name}_in_week'].sum()}")


def charts(priced: pl.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    depth = priced.filter(pl.col("depth") > 0)["depth"].to_numpy()
    sns.histplot(depth, bins=50, ax=ax[0])
    ax[0].set(
        xlabel="discount depth when price is below regular",
        ylabel="item-weeks",
        yscale="log",
    )
    share = (
        priced.group_by("week_start")
        .agg(share=(pl.col("depth") >= DISCOUNT_MIN).mean())
        .sort("week_start")
    )
    ax[1].plot(share["week_start"].to_numpy(), share["share"].to_numpy())
    ax[1].set(xlabel="week", ylabel=f"share of items >= {DISCOUNT_MIN:.0%} off")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "discounts.png", dpi=120)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    weekly = training_period(load_data(), holdout_start()).collect()
    price_availability(weekly)
    priced = discounts(weekly)
    price_cuts(weekly)
    calendar_rates(weekly)
    charts(priced)


if __name__ == "__main__":
    main()
