"""EDA 3: per-item autocorrelation of weekly units, training period only.

Rank-based (Spearman), per item, summarised across items. No significance
bands, because they assume Gaussian noise. Two views:
  raw    - units as they are
  resid  - log1p units after removing each item's mean and the cross-item
           weekly average, so only item-specific persistence remains
Charts go to eda_output/ (git-ignored). Only summary numbers are printed.
Run: uv run python eda/autocorrelation.py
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
LAGS = [*range(1, 14), 26, 51, 52, 53]
MIN_WEEKS = 104  # so that lag 52 has at least 52 pairs per item


def prepare() -> pl.DataFrame:
    weekly = training_period(load_data(), holdout_start()).collect()
    # Active weeks are contiguous from the first price week (checked in EDA 2),
    # so a shift within an item is an exact lag in weeks.
    active = weekly.filter(pl.col("sell_price").is_not_null()).select(
        *ITEM, "week_start", "units"
    )
    active = active.filter(pl.len().over(ITEM) >= MIN_WEEKS)
    active = active.with_columns(z=pl.col("units").cast(pl.Float64).log1p())
    active = active.with_columns(c=pl.col("z") - pl.col("z").mean().over(ITEM))
    active = active.with_columns(
        resid=pl.col("c") - pl.col("c").mean().over("week_start")
    )
    mean_units = active.group_by(ITEM).agg(m=pl.col("units").mean())
    lo, hi = (mean_units["m"].quantile(q) for q in (1 / 3, 2 / 3))
    bands = mean_units.with_columns(
        band=pl.when(pl.col("m") <= lo)
        .then(pl.lit("low volume"))
        .when(pl.col("m") <= hi)
        .then(pl.lit("mid volume"))
        .otherwise(pl.lit("high volume"))
    ).select(*ITEM, "band")
    return active.join(bands, on=ITEM)


def lag_correlations(active: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for k in LAGS:
        lagged = active.with_columns(
            units_lag=pl.col("units").shift(k).over(ITEM),
            resid_lag=pl.col("resid").shift(k).over(ITEM),
        ).drop_nulls("units_lag")
        part = lagged.group_by(*ITEM, "band").agg(
            raw=pl.corr("units", "units_lag", method="spearman"),
            resid=pl.corr("resid", "resid_lag", method="spearman"),
        )
        parts.append(part.with_columns(lag=pl.lit(k)))
    out = pl.concat(parts)
    n_before = out.height
    out = out.filter(pl.col("raw").is_finite() & pl.col("resid").is_finite())
    print(f"items x lags dropped for constant series: {n_before - out.height}")
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    active = prepare()
    print("items used:", active.select(ITEM).unique().height)
    ac = lag_correlations(active)

    print("\nmedian (25th-75th percentile) across items, Spearman:")
    print(f"{'lag':>4}  {'raw':>22}  {'item-specific':>22}")
    for k in LAGS:
        sub = ac.filter(pl.col("lag") == k)
        cells = []
        for col in ("raw", "resid"):
            q1, q2, q3 = (sub[col].quantile(q) for q in (0.25, 0.5, 0.75))
            cells.append(f"{q2:+.2f} ({q1:+.2f} to {q3:+.2f})")
        print(f"{k:>4}  {cells[0]:>22}  {cells[1]:>22}")

    print("\nmedian by volume band, item-specific view:")
    pivot = (
        ac.group_by("lag", "band")
        .agg(m=pl.col("resid").median())
        .pivot(on="band", index="lag", values="m")
        .sort("lag")
    )
    print(pivot.select("lag", "low volume", "mid volume", "high volume"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    pos = {k: i for i, k in enumerate(LAGS)}
    for ax, col, title in zip(
        axes,
        ("raw", "resid"),
        ("raw units", "item-specific (shared weekly shape removed)"),
        strict=True,
    ):
        for band, color in zip(
            ("low volume", "mid volume", "high volume"),
            ("C0", "C1", "C2"),
            strict=True,
        ):
            med = (
                ac.filter(pl.col("band") == band)
                .group_by("lag")
                .agg(m=pl.col(col).median())
                .sort("lag")
            )
            ax.plot(
                [pos[k] for k in med["lag"]],
                med["m"],
                marker="o",
                ms=3,
                label=band,
                color=color,
            )
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(LAGS)), [str(k) for k in LAGS], rotation=90)
        ax.set(xlabel="lag (weeks)", title=title)
    axes[0].set_ylabel("median Spearman autocorrelation across items")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "autocorrelation.png", dpi=120)


if __name__ == "__main__":
    main()
