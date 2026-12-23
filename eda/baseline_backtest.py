"""Baselines on rolling-origin folds inside the training period.

Four folds of 26 test origins. Baselines do not train, so the spread across
folds is the backtest variation that monitoring thresholds will later use.
Only aggregate metrics are printed.
Run: uv run python eda/baseline_backtest.py
"""

import polars as pl

from forecast_mlops.backtest import make_folds
from forecast_mlops.baselines import (
    at_horizons,
    naive_forecasts,
    trailing_quantile_forecasts,
)
from forecast_mlops.data_loader import load_data
from forecast_mlops.metrics import ITEM, calibration, evaluate, item_history_stats
from forecast_mlops.split import holdout_start, training_period

N_FOLDS, TEST_LEN = 4, 26
WINDOWS = (4, 13, 26)


def build_forecasts(active: pl.DataFrame, builder, folds) -> pl.DataFrame:
    rows = at_horizons(builder(active))
    parts = []
    for fold in folds:
        stats = item_history_stats(active, fold.test_origins[0])
        part = (
            rows.filter(pl.col("week_start").is_in(fold.test_origins))
            .join(stats, on=ITEM)
            .with_columns(fold=pl.lit(fold.index))
        )
        parts.append(part)
    return pl.concat(parts)


def main() -> None:
    weekly = training_period(load_data(), holdout_start()).collect()
    active = weekly.filter(pl.col("sell_price").is_not_null()).select(
        *ITEM, "week_start", "units"
    )
    weeks = sorted(active["week_start"].unique().to_list())
    folds = make_folds(weeks, N_FOLDS, TEST_LEN)
    for f in folds:
        print(
            f"fold {f.index}: origins {f.test_origins[0]} to {f.test_origins[-1]}, "
            f"last training origin {f.last_train_origin}"
        )

    baselines = {
        f"trailing {w}w quantiles": (lambda a, w=w: trailing_quantile_forecasts(a, w))
        for w in WINDOWS
    }
    baselines["naive last week"] = naive_forecasts

    results = {}
    for name, builder in baselines.items():
        results[name] = build_forecasts(active, builder, folds)

    print("\noverall (all folds and horizons):")
    for name, fc in results.items():
        r = evaluate(fc.with_columns(all=pl.lit(1)), ["all"]).row(0, named=True)
        print(
            f"  {name:<26} WSPL {r['wspl']:.3f}  SPL {r['spl']:.3f}  "
            f"NPL {r['npl']:.3f}  (items {r['items']}, excluded {r['items_excluded']})"
        )

    print("\nWSPL by fold (spread = backtest variation):")
    for name, fc in results.items():
        e = evaluate(fc, ["fold"])
        print(f"  {name:<26}", *(f"{v:.3f}" for v in e["wspl"]))

    print("\nWSPL by horizon:")
    for name, fc in results.items():
        e = evaluate(fc, ["h"])
        print(
            f"  {name:<26}",
            *(f"h{h}={v:.3f}" for h, v in zip(e["h"], e["wspl"], strict=True)),
        )

    print("\nWSPL by volume band (SPL in brackets):")
    for name, fc in results.items():
        e = evaluate(fc, ["band"])
        print(
            f"  {name:<26}",
            *(
                f"{b}: {w:.3f} ({s:.3f})"
                for b, w, s in zip(e["band"], e["wspl"], e["spl"], strict=True)
            ),
        )

    best = "trailing 13w quantiles"
    print(f"\ncalibration of {best} by horizon:")
    print(calibration(results[best], ["h"]))
    print(f"\ncalibration of {best} by volume band:")
    print(calibration(results[best], ["band"]))


if __name__ == "__main__":
    main()
