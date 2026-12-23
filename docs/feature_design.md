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
horizon (settled by the comparison below). Leak-free by construction and matches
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

**D4. Lag set (open).** EDA proposes (Findings 3), the backtest decides.

### Backtest rule that follows from this
A training row at origin `T` has a target up to week `T + 4`. So the last
training origin must be at least 4 weeks before the first test origin,
otherwise training targets overlap the test period. Folds are time-ordered
only, never random.

### Model strategy for horizons 1-4 (open, settled by backtest)
Three strategies are candidates. Compare them on the same folds:

| Strategy | Median forecast | Intervals |
|---|---|---|
| A. Recursive: one `h = 1` model, predictions fed back as lags | yes | calibrated afterwards (for example scaling by empirical error ratios per horizon) |
| B. One model per horizon | yes | direct |
| C. One global model with `h` as a feature | yes | direct |

Horizon groups are out of scope. They apply to a much longer horizon (for
example 1-13 weeks), where a model per horizon gets expensive: fit one model
per group of horizons and keep `h` as a feature within the group.

What to measure:
- Pinball loss by horizon and quantile.
- Interval coverage by horizon (does the 10-90 interval cover about 80%?).
  Recursive forecasting is most at risk here.
- Whether interval width grows with `h`.
- Training time, and the number of artefacts to serve and monitor.

Expected trade-offs, to be checked and not assumed:
- C shares structure across horizons and tends to give smoother quantiles, with
  fewer models to serve. But the four rows from one origin are not independent
  samples, and hyperparameters are shared across horizons.
- B allows per-horizon features and settings. It has more models (horizons
  times quantiles).
- A needs the least training, but errors compound, and its intervals are not
  direct.

Fold rule for B and C: all rows from one origin stay in the same fold, and the
purge uses the longest horizon (4 weeks) for every row. Splitting by row would
leak.

### Evaluation metrics (decided)
The service outputs quantiles, so evaluation uses the pinball loss.
Pinball loss for one actual `y` and predicted quantile `q` at level `tau`:
`max(tau * (y - q), (tau - 1) * (y - q))`.

**Headline: weighted scaled pinball loss (WSPL).**
1. Average the pinball loss over test origins, horizons and quantile levels,
   per item.
2. Divide by the item's scale `s`: the mean absolute week-to-week change in
   units over its active training weeks (training weeks only, so no leakage).
3. Weight each item by its share of training-period units and sum.

Also reported:
- **Unweighted scaled pinball loss.** Same, but every item counts equally.
  A guardrail for the long tail.
- **Normalised pinball loss.** Total pinball loss divided by total units
  sold. Easy to explain, but dominated by the head and not comparable across
  items.
- **Skill against a baseline.** The headline divided by the same metric for a
  simple baseline: empirical quantiles of each item's last 13 weeks. Below 1
  means the model adds value. The same baseline is used in the monitoring step.

Diagnostics (not part of the headline):
- Calibration per quantile level and horizon: the share of actuals at or below
  the predicted quantile should be close to `tau`.
- Coverage of the 10-90 interval (target about 80%) and its mean width, scaled
  like the headline. Coverage alone is met by wide intervals.
- Interval (Winkler) score: width plus a penalty for misses.
- Quantile crossing rate (target: zero).

Reporting cuts: by horizon, by demand pattern, by volume band and by history
length. Only aggregate numbers are kept.

Cautions:
- Weekly demand is integer and many items have zero weeks. If an item has a
  38% chance of zero, its 10th percentile is 0 and the share of actuals at or
  below it is about 38%, not 10%. Read calibration by pattern group, and also
  check "strictly below".
- Items with `s = 0` (flat series) cannot be scaled. Exclude them and report
  how many.
- The quantile levels are open. Proposed: 0.1, 0.5, 0.9.

## 2. EDA plan

Purpose: propose the lag and window set (D4), the target transformation and
the metric. EDA proposes; the backtest decides.

### Rules
- **Hold-out first.** The final 52 weeks are the hold-out: weeks starting
  2015-05-23 to 2016-05-14 (ending 2016-05-20). The 225 earlier weeks are the
  training period. EDA uses the training period only, because choosing lags
  or transforms from a plot is a form of selection.
  - 52 weeks covers the full seasonal cycle. 26 weeks would include Black
    Friday, Christmas and Easter but miss late May to mid November.
  - Each annual event appears once in the hold-out, so use it to confirm
    overall error and the chosen feature subset, not to judge single events.
  - Lag 52 is usable for hold-out rows, because history is allowed. Only
    target values and model fitting stay out of the hold-out.
  - Backtest folds for tuning sit inside the training period.
  - In code: start every EDA and backtest script with
    `training_period(load_data(), holdout_start())` (`split.py`). The start
    date lives in `config.toml`.
  - When targets are built, a training origin `T` must also have `T + 4`
    before the hold-out start, or its target falls inside the hold-out.
- **Normalise within item.** Pooled statistics are dominated by item scale.
  Divide by the item's trailing mean, or compute per item and summarise the
  distribution across items.
- **No normality-based tools.** No Pearson, no VIF, no pooled autocorrelation.
- **Charts stay local.** EDA charts go to a git-ignored folder. Only written
  findings, with their numbers, are committed.

### Target
- Per-item distributions of mean weekly units, share of zero weeks, and max
  to median ratio.
- Demand pattern by Syntetos-Boylan: average demand interval against the
  squared coefficient of variation of non-zero demand.
- Volume concentration (Lorenz) curve.
- Variance against mean on log-log axes, to guide loss and transformation.
  Quantiles commute with monotone transforms, so `log1p(units)` is a valid
  option for the quantile model.

### Features
- Price as discount depth against the item's regular price (history up to the
  point in time only), not absolute price.
- Share of weeks each event and SNAP flag is active.
- Missingness against launch date: null price means not yet on sale.

### Association
- Feature to feature: Spearman on within-item normalised values, clustered by
  1 - |Spearman| to show redundant groups.
- Feature to target: binned lift plots (units relative to item baseline).
- Lags: autocorrelation of the normalised log1p series per item, summarised by
  median and spread per lag. Lag 52 is noisy with about 5 years of data.
- Price response: units against baseline by discount depth.

### Outputs
- A candidate lag and window list (closes D4).
- A decision on the target transformation, with the evidence.
- Notes on anything that surprised us.

### Findings 1: target distribution (`eda/target_distribution.py`)
Training period only, `CA_1`, 3,039 items with at least one priced week (10
never priced in the training weeks). Active weeks start at the first price week.

- **Most items sell most weeks at weekly level.** Syntetos-Boylan pattern:
  smooth 1,761 items (82% of units), intermittent 914 (12%), lumpy 178 (2%),
  erratic 114 (5%), too short (< 26 active weeks) 72. Median zero-week share
  is 8% for smooth items and about 38% for intermittent and lumpy ones.
  These cutoffs come from forecasting literature that mostly used coarser
  data. Weekly aggregation hides much of the daily intermittency, so the
  labels are not comparable with daily M5 results.
- **Volume is concentrated.** The top 10% of items carry 54% of units, the
  top 20% carry 70%, the top 50% carry 91%. A volume-weighted error metric
  mostly measures the head of the range; an unweighted one gives the long
  tail equal say. We need to state which one we report, and probably both.
- **Variance grows faster than Poisson.** On log-log axes, variance against
  mean has a slope of about 1.5 (Poisson is 1, variance proportional to the
  mean squared is 2). Noise is larger for big items, so a single constant-
  error loss would be dominated by them. Quantile loss on raw units works but
  the spread differs by item size.
- **Item level is roughly log-normal.** Mean weekly units per item is close to
  symmetric on a log scale, which supports testing `log1p(units)` for the
  target.

Implications to test, not decisions yet:
- Backtest raw units against `log1p(units)` for the quantile model.
- Report error by pattern group and by volume band, not one pooled number.
- A scale-free metric (error relative to a naive forecast) lets small and
  large items be compared.
- `weeks_of_history` and an intermittency feature matter for the 72 short
  items and the 38%-zero groups.

### Findings 2: price, events and SNAP (`eda/feature_checks.py`)
Training period only, `CA_1`. Regular price in this EDA is the highest price in
the previous 13 weeks (past weeks only). A week counts as discounted at 5% off
or more.

- **Null prices are all pre-launch.** 23.5% of item-weeks have no price. All
  of them are before the item's first price week, no item has a gap after
  launch, and no units were sold in any null-price week. This supports the D3
  rule that history starts at the first price week.
- **Genuine promotions are rare.** Only 2.7% of item-weeks are discounted, and
  984 of 3,038 items are ever discounted. When price is below regular, the
  median depth is 7% and the 95th percentile is 23%.
- **Most cuts are permanent.** Of 1,362 week-on-week cuts of 5% or more, only
  24% return to the old price within 8 weeks, and only 272 items have such a
  temporary cut. Price rises of 5% or more (2,074) outnumber cuts. The typical
  "discounted" item shows 5.8% of weeks discounted, which is 13 of 225 weeks:
  the length of my 13-week reference window. That is an artefact: a single
  permanent cut looks like a discount for 13 weeks.
- **Discounting declines over time.** The share of items 5% off or more falls
  from about 8% in early 2011 to about 2% from 2014. Why it peaks early is not
  established (it may be launch-period price settling). A few item-weeks show
  depths near 100%, which looks like a data quirk.
- **Calendar flags.** 48% of weeks contain an event day. SNAP (CA) days per
  week: 0 days in 47% of weeks, 7 days in 13%, and the rest spread evenly.
  Black Friday and Christmas each occur in 4 training weeks, Easter in 5.

Implications:
- Price signal in this data is thin, so the model will learn little about
  price response from M5. This fits the plan: the price response used in the
  pricing step is set by the owner, not learned.
- Candidate price features: price relative to the item's recent regular price
  (as defined by D2, from history up to `T`), weeks since last price change,
  and week-on-week price change. The discount flag should not be read as
  "promotion".
- With only 4-5 occurrences of each annual event in training, event effects
  are estimated from few examples. Keep event features few, and check their
  stability across backtest folds in step 2.
- Price variation changes over time, so the drift check should watch it.

### Findings 3: autocorrelation (`eda/autocorrelation.py`)
Training period only, `CA_1`, 2,465 items with at least 104 active weeks.
Spearman autocorrelation per item, summarised across items (median, and 25th
to 75th percentile). No significance bands, because they assume Gaussian noise.
"Item-specific" removes each item's mean and the cross-item weekly average.

- **Autocorrelation is positive and decays slowly.** Median 0.43 at lag 1,
  0.32 at lag 4, 0.19 at lag 8, 0.09 at lag 13 (25th-75th percentile at lag 1:
  0.23 to 0.62). It never turns negative.
- **Raw and item-specific views are almost identical.** The shared weekly
  shape across items explains little of the autocorrelation. What remains is
  item-level persistence.
- **Annual lags are weak.** Lags 51-53 have a median of about 0.02-0.03
  (25th-75th percentile about -0.08 to +0.14), and lag 26 about 0.01.
- **Volume matters.** At lag 1 the median is 0.31 for low-volume items, 0.45
  for mid and 0.54 for high. Counts of small items are noisy, which pulls
  correlation towards zero, so this is not necessarily weaker dynamics.
- Seven item-lag pairs were dropped for constant series.

How far to trust this:
- A slow decay with no negative values is what a slowly moving item level
  looks like, so part of this is level drift (non-stationarity), not short
  memory. A weak lag-52 value does not mean there is no yearly pattern: level
  drift and noise can hide it. The backtest has to settle that.
- For a forecast at horizon `h`, the most recent observation (week `T`) is
  `h` weeks before the target, so the relevant autocorrelation falls from
  about 0.43 at `h = 1` to about 0.32 at `h = 4`. Recent history carries less
  information at longer horizons.

Candidate pool for D4 (proposals, to be pruned in step 2):
- Lags of units at 0, 1, 2, 3 (origin-anchored, so lag 0 is week `T`).
- Rolling mean of units over 4, 8, 13 and 26 weeks. The slow decay and the
  noise of low-volume items both favour smoothed level estimates.
- Rolling share of zero weeks and weeks since last sale (intermittency).
- A same-week-last-year value, kept as a cheap test of the weak annual signal.

### Findings 0: validation and aggregate series (`validate_weekly`, `eda/aggregate_series.py`)
Validation ran on all weeks (integrity checks, not modelling choices). The
aggregate series uses the training period only.

- **All eight integrity checks pass on the real data:** no duplicate rows, null
  or negative units, non-positive prices, week gaps or items with differing
  week counts, no units sold without a price, no price missing after launch.
  A frame with planted faults trips the right checks. These checks are meant to
  become the input checks in monitoring.
- **Growth is driven by assortment, not by demand per item.** Over four
  consecutive 52-week blocks (relative to the first): total units x1.13, x1.26,
  x1.28; items on sale x1.25, x1.47, x1.66; units per item on sale x0.91, x0.86,
  x0.77. The store sells more in total, but each item sells less as the range
  grows. The item level is therefore not stationary.
- **The total is noisy but not spiky.** Only 3 weeks sit more than 15% from the
  local median: the week after Black Friday in 2011 and 2012 (x0.82, x0.80) and
  the Christmas week of 2012 (x0.84). The same post-Black-Friday dip is not seen
  in later years.
- **Categories show level shifts.** Household steps up in mid-2012, and Hobbies
  falls through late 2012 then recovers in early 2013. The cause is not known
  from this data. Shifts like these argue for category-level features and for
  rolling-window level estimates over long fixed lags.
- **The first weeks are left-censored.** About 1,200 items are already priced in
  the first week, and the count climbs quickly over the first weeks. For those
  items, "first price week" is the start of the data, not the true launch. So
  `weeks_of_history` is capped for them. Treat it carefully.
- **Item-level spikes are rare and spread out.** 2,955 item-weeks (0.56%) exceed
  10 times the item's median, with no single week holding more than 29. They do
  not cluster on one event. Pinball loss is robust to these, so clipping is not
  needed up front.

Additions to the candidate pool (D4) from this:
- Category and department rolling mean of units (history up to `T`), to carry
  shared level shifts.
- Number of items on sale in the store (history up to `T`), for assortment
  dilution.
- Follow-up in the loader: it currently drops department and category. They are
  needed as static attributes.

### Findings 4: baselines (`eda/baseline_backtest.py`)
Four rolling-origin folds of 26 weekly origins each, inside the training period
(origins 2013-04-27 to 2015-04-18, horizons 1-4, quantiles 0.1, 0.5, 0.9).
Baselines do not train. Scale and weights come from weeks before each fold.
Metric code: `metrics.py`; folds: `backtest.py`; baselines: `baselines.py`.

Headline (weighted scaled pinball loss, lower is better):

| Baseline | WSPL | SPL (unweighted) | NPL |
|---|---|---|---|
| Trailing 4-week empirical quantiles | 0.383 | 0.417 | 0.158 |
| Trailing 13-week empirical quantiles | **0.369** | 0.399 | 0.152 |
| Trailing 26-week empirical quantiles | 0.378 | 0.405 | 0.154 |
| Naive last week (no spread) | 0.546 | 0.650 | 0.232 |

- **The 13-week window is the reference baseline.** It is best overall. A model
  must beat 0.369 to add value, and skill is reported as the ratio to it.
- **The naive point forecast is 48% worse.** Quantiles from recent history are
  a much stronger floor than a single number.
- **Window choice depends on horizon.** The 4-week window is best at horizon 1
  (0.328 against 0.339) and worst at horizon 4 (0.432 against 0.395). Recent
  data helps next week and hurts four weeks out. This is a reason to model the
  horizons properly.
- **Backtest variation across folds** for the 13-week baseline: 0.380, 0.381,
  0.367, 0.354 (range 0.027, about 7% of the mean). This is the spread the
  monitoring thresholds will use.
- **Calibration of the 13-week baseline is off.** The share of actuals strictly
  below the 10th percentile is 12-14% (nominal 10%). The share at or below the
  90th percentile is about 83-84% (nominal 90%), so the upper quantile is too
  low. The 10-90 interval covers 72% at horizon 1, falling to 69% at horizon 4
  (nominal 80%). Coverage is worse for high-volume items (66%) than low-volume
  (77%).
- **Ties flatter inclusive measures.** About 20% of actuals equal the 10th
  percentile exactly (at or below: 32.5%, strictly below: 12%), mostly zero
  weeks. Coverage that counts equality is generous for zero-heavy items. Report
  strict versions as well.

Limitations:
- Items launched inside a fold have no history at the fold start, so they are not
  scored: 1.4-3.5% of rows per fold. These are the cold-start items, so the D3
  check (error by history length) needs its own evaluation with a fallback
  scale.
- 33 items are excluded for a null or zero scale (under two history weeks, or
  flat history).
- Backtest windows overlap in calendar time with the EDA that chose the
  candidate features. That is acceptable because the hold-out stays untouched.

## Notes for later sections
- Section 3: the candidate pool, one line per feature with its reason.
- Section 4: how the probe features and the importance floor will be used.
