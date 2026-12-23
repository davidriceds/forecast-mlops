"""EDA 0: aggregate and segment time series, training period only.

What a forecaster looks at first: level, trend, seasonality, assortment change,
spikes. Charts go to eda_output/ (git-ignored); only summary numbers print.
Run: uv run python eda/aggregate_series.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import seaborn as sns  # noqa: E402

from forecast_mlops.data_loader import load_data  # noqa: E402
from forecast_mlops.split import holdout_start, training_period  # noqa: E402

OUT = Path("eda_output")
ITEM = ["store_id", "item_id"]
SPIKE_RATIO = 10  # units above 10x the item's median (at least 1) is a spike


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    weekly = training_period(load_data(), holdout_start()).collect()
    # Category is the first part of the item id, for example FOODS_3_123.
    active = weekly.filter(pl.col("sell_price").is_not_null()).with_columns(
        category=pl.col("item_id").cast(pl.Utf8).str.split("_").list.first()
    )

    total = (
        active.group_by("week_start")
        .agg(units=pl.col("units").sum(), items=pl.len())
        .with_columns(per_item=pl.col("units") / pl.col("items"))
        .sort("week_start")
    )
    by_cat = (
        active.group_by("week_start", "category")
        .agg(units=pl.col("units").sum())
        .sort("week_start")
    )

    # Level and assortment by consecutive 52-week blocks, newest last.
    n = total.height
    blocks = (
        total.with_row_index("i")
        .with_columns(block=(pl.col("i").cast(pl.Int64) - (n % 52)) // 52)
        .filter(pl.col("block") >= 0)
    )
    summary = (
        blocks.group_by("block")
        .agg(
            units=pl.col("units").sum(),
            mean_active_items=pl.col("items").mean(),
            per_item=pl.col("per_item").mean(),
        )
        .sort("block")
    )
    base = summary.row(0, named=True)
    print("52-week blocks (oldest first), relative to the first block:")
    for r in summary.iter_rows(named=True):
        print(
            f"  block {r['block'] + 1}: units x{r['units'] / base['units']:.2f}, "
            f"active items x{r['mean_active_items'] / base['mean_active_items']:.2f}, "
            f"units per active item x{r['per_item'] / base['per_item']:.2f}"
        )

    # Weeks far from their local level (centred 9-week rolling median).
    odd = (
        total.with_columns(
            ratio=pl.col("units")
            / pl.col("units").rolling_median(window_size=9, center=True)
        )
        .filter((pl.col("ratio") < 0.85) | (pl.col("ratio") > 1.15))
        .sort("week_start")
    )
    print(f"\nweeks where total units are >15% from the local median: {odd.height}")
    for r in odd.iter_rows(named=True):
        print(f"  week of {r['week_start']}: x{r['ratio']:.2f}")

    # Item-week spikes against the item's own median.
    spikes = active.with_columns(
        med=pl.col("units").median().over(ITEM).clip(lower_bound=1)
    ).filter(pl.col("units") > SPIKE_RATIO * pl.col("med"))
    print(
        f"\nitem-weeks above {SPIKE_RATIO}x the item median: {spikes.height} "
        f"({spikes.height / active.height:.3%} of {active.height})"
    )
    print("  weeks holding the most spikes:")
    for r in (
        spikes.group_by("week_start")
        .len()
        .sort("len", descending=True)
        .head(5)
        .iter_rows()
    ):
        print(f"    week of {r[0]}: {r[1]}")

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    ax[0, 0].plot(total["week_start"], total["units"])
    ax[0, 0].set(title="total weekly units, CA_1")
    for cat, g in by_cat.group_by("category", maintain_order=True):
        ax[0, 1].plot(g["week_start"], g["units"], label=cat[0])
    ax[0, 1].set(title="weekly units by category", yscale="log")
    ax[0, 1].legend()
    ax[1, 0].plot(total["week_start"], total["items"])
    ax[1, 0].set(title="items on sale (priced)")
    ax[1, 1].plot(total["week_start"], total["per_item"])
    ax[1, 1].set(title="units per item on sale")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "aggregate_series.png", dpi=120)


if __name__ == "__main__":
    main()
