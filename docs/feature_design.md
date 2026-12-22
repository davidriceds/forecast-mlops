# Feature design

Status: draft. Section 1 only. Decisions are the owner's; **OPEN** means undecided.
No data rows belong in this file, only definitions and aggregate results.

## 1. What is known at forecast time

### Vocabulary
- **Origin `T`**: the last completed week. At forecast time we know what
  happened up to and including week `T`, and nothing after it.
- **Horizon `h`**: how many weeks ahead we forecast, `h = 1..4`.
- **Target**: units sold in week `T + h`, for one store and item.

### The rule
A feature used to forecast week `T + h` may only be built from:
1. **Future-known inputs**: things fixed by the calendar or by plan, for any
   week, including `T + h`.
2. **History up to `T`**: anything derived from sales (or other observed
   values) in weeks `<= T`.

Anything else is leakage. That includes sales in weeks `> T`, and statistics
computed over the whole dataset (for example an item's all-time mean), because
in a backtest those include the weeks being predicted.

### Feature groups against the rule

| Group | Known when | Rule |
|---|---|---|
| Calendar and events (week of year, Black Friday, Easter, Christmas, SNAP days) | Any future week | Computed from the date of `T + h`. Always allowed. |
| Item and store attributes (department, category, store) | Always | Static. Allowed. |
| Lags and rolling statistics of units | Up to `T` | Anchored at `T`, never at `T + h`. |
| Intermittency (share of zero weeks, weeks since last sale) | Up to `T` | Same as lags: weeks `<= T` only. |
| Price at the target week | Planned price, known | Trained on observed prices. Defaults to full price if no discount is loaded (D2). |
| Price history (last price, recent change) | Up to `T` | Weeks `<= T` only. |

### Decisions

**D1. Row layout (decided).** One training row is one item at one origin `T`.
Features are anchored at `T`: "lag 0" is week `T`, "lag 1" is week `T - 1`.
The same features serve every horizon. Horizon is a feature or one model per
horizon (decided in the model step). Leak-free by construction and matches
serving: the API receives history up to `T` and a horizon.

**D2. Price at the target week (decided).** The model is trained on historically
observed prices. At forecast time the price for `T + h` is a known input: the
planned price from the discount sources (the G2 system event or the Future
Price Loader). If no discount has been loaded for that week, the input is full
price.
- *Definition needed:* "full price" must be computed from history up to `T`
  (for example the item's modal price over the last N weeks), never from the
  whole dataset.
- *Known risk, train/serve skew:* in training, the price for `T + h` is what
  eventually happened, including discounts that in real life may not have been
  loaded yet at origin `T`. At serving those weeks would default to full price.
  M5 has no load dates, so the backtest cannot measure this and will look
  better than live use. State it as a limitation wherever backtest results
  are reported.

**D3. Cold start (decided).** An item with one week of history is forecast by
the same model. No separate cold start model.
- History starts at the item's first price week, not at the start of the
  dataset (M5 shows no price before launch, and zero sales).
- Lags and rolling features are null when the history is too short. LightGBM
  accepts nulls.
- Add `weeks_of_history` as a feature, so the model knows when a rolling mean
  rests on two weeks and when it rests on two years.
- The backtest reports error by history length, to show the one-model choice
  holds for new items.

**D4. Lag set (open).** Decided by EDA (section 2), tested by the backtest.
Candidate lags and windows are listed after EDA, not before.

### Backtest rule that follows from this
A training row at origin `T` has a target up to week `T + 4`. So the last
training origin must be at least 4 weeks before the first test origin,
otherwise training targets overlap the test period. Folds are time-ordered
only, never random.

### Notes for later sections
- Section 2: the candidate pool, one line per feature with its reason.
- Section 3: how the probe features and the importance floor will be used.
