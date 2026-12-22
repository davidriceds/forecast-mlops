"""EDA 1: per-item distribution of weekly units, training period only.

Charts go to eda_output/ (git-ignored). Only summary numbers are printed.
Run: uv run python eda/target_distribution.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import seaborn as sns  # noqa: E402

from forecast_mlops.data_loader import load_data  # noqa: E402
from forecast_mlops.split import holdout_start, training_period  # noqa: E402

OUT = Path("eda_output")
ADI_CUT, CV2_CUT = 1.32, 0.49  # Syntetos-Boylan cutoffs
MIN_WEEKS = 26  # fewer active weeks than this: classification is unreliable


def item_summary() -> pl.DataFrame:
    weekly = training_period(load_data(), holdout_start())
    # An item is active from its first price week (design note, D3).
    active = weekly.filter(pl.col("sell_price").is_not_null())
    nonzero = pl.col("units").filter(pl.col("units") > 0)
    return (
        active.group_by("store_id", "item_id")
        .agg(
            n_weeks=pl.len(),
            mean_units=pl.col("units").mean(),
            var_units=pl.col("units").var(),
            max_units=pl.col("units").max(),
            n_nonzero=(pl.col("units") > 0).sum(),
            nz_mean=nonzero.mean(),
            nz_std=nonzero.std(),
        )
        .with_columns(
            zero_share=1 - pl.col("n_nonzero") / pl.col("n_weeks"),
            adi=pl.col("n_weeks") / pl.col("n_nonzero"),
            cv2=(pl.col("nz_std") / pl.col("nz_mean")) ** 2,
            max_over_mean=pl.col("max_units") / pl.col("mean_units"),
        )
        .with_columns(
            pattern=pl.when(pl.col("n_nonzero") == 0)
            .then(pl.lit("no demand"))
            .when(pl.col("n_weeks") < MIN_WEEKS)
            .then(pl.lit("too short"))
            .when(pl.col("adi") < ADI_CUT)
            .then(
                pl.when(pl.col("cv2") < CV2_CUT)
                .then(pl.lit("smooth"))
                .otherwise(pl.lit("erratic"))
            )
            .otherwise(
                pl.when(pl.col("cv2") < CV2_CUT)
                .then(pl.lit("intermittent"))
                .otherwise(pl.lit("lumpy"))
            )
        )
        .collect()
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    items = item_summary()

    print("items:", items.height)
    print(
        "active weeks per item, quantiles 5/25/50/75/95:",
        items["n_weeks"].quantile(0.05),
        items["n_weeks"].quantile(0.25),
        items["n_weeks"].median(),
        items["n_weeks"].quantile(0.75),
        items["n_weeks"].quantile(0.95),
    )
    print("\npattern counts and volume share:")
    total = (items["mean_units"] * items["n_weeks"]).sum()
    summary = (
        items.group_by("pattern")
        .agg(
            items=pl.len(),
            volume_share=(pl.col("mean_units") * pl.col("n_weeks")).sum() / total,
            median_zero_share=pl.col("zero_share").median(),
        )
        .sort("items", descending=True)
    )
    print(summary)

    classified = items.filter(
        pl.col("pattern").is_in(["smooth", "erratic", "intermittent", "lumpy"])
    )

    # 1. Mean weekly units and zero share across items.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pos = items.filter(pl.col("mean_units") > 0)["mean_units"].to_numpy()
    sns.histplot(np.log10(pos), bins=40, ax=ax[0])
    ax[0].set(xlabel="log10 mean weekly units (per item)", ylabel="items")
    zs = np.sort(items["zero_share"].to_numpy())
    ax[1].plot(zs, np.arange(1, len(zs) + 1) / len(zs))
    ax[1].set(
        xlabel="share of zero weeks (per item)", ylabel="cumulative share of items"
    )
    fig.tight_layout()
    fig.savefig(OUT / "item_level_distributions.png", dpi=120)

    # 2. ADI against CV2, with the classification cutoffs.
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.scatterplot(
        x=classified["adi"].to_numpy(),
        y=classified["cv2"].to_numpy(),
        hue=classified["pattern"].to_numpy(),
        s=12,
        alpha=0.6,
        ax=ax,
    )
    ax.axvline(ADI_CUT, color="grey", ls="--")
    ax.axhline(CV2_CUT, color="grey", ls="--")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="ADI (weeks between sales)",
        ylabel="CV² of non-zero weeks",
    )
    fig.tight_layout()
    fig.savefig(OUT / "adi_cv2.png", dpi=120)

    # 3. Volume concentration (Lorenz) curve.
    vol = np.sort((items["mean_units"] * items["n_weeks"]).to_numpy())[::-1]
    cum_vol = np.cumsum(vol) / vol.sum()
    frac_items = np.arange(1, len(vol) + 1) / len(vol)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(frac_items, cum_vol)
    ax.set(xlabel="share of items (largest first)", ylabel="share of total units")
    fig.tight_layout()
    fig.savefig(OUT / "volume_concentration.png", dpi=120)
    for q in (0.1, 0.2, 0.5):
        print(
            f"top {q:.0%} of items carry {cum_vol[int(q * len(vol)) - 1]:.1%} of units"
        )

    # 4. Variance against mean (Taylor's law) on log-log axes.
    tl = items.filter(
        (pl.col("mean_units") > 0)
        & (pl.col("var_units") > 0)
        & (pl.col("n_weeks") >= MIN_WEEKS)
    )
    lm, lv = np.log10(tl["mean_units"].to_numpy()), np.log10(tl["var_units"].to_numpy())
    slope, intercept = np.polyfit(lm, lv, 1)
    print(
        f"\nlog10(variance) = {intercept:.2f} + {slope:.2f} * log10(mean)"
        " (slope 1 = Poisson-like, 2 = variance grows with mean squared)"
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(lm, lv, s=6, alpha=0.4)
    xs = np.array([lm.min(), lm.max()])
    ax.plot(xs, intercept + slope * xs, color="C3", label=f"slope {slope:.2f}")
    ax.plot(xs, xs, color="grey", ls="--", label="Poisson (slope 1)")
    ax.set(xlabel="log10 mean weekly units", ylabel="log10 variance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "variance_vs_mean.png", dpi=120)


if __name__ == "__main__":
    main()
