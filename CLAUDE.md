# forecast-mlops

A small, production-style forecasting service built to demonstrate and
practise MLOps: tests, packaging, containers, CI/CD, deployment,
monitoring and rollback. The model is deliberately simple; the delivery
practices are the point.

## Working style (important)
- The owner is learning. Before each change, explain what you are doing,
  why, and how it fits the wider repo and MLOps picture.
- Work in small steps and small commits. Show diffs; do not batch big changes.
- The owner writes the core logic, with Claude assisting: tests for key
  functions, the sense-check rules, the LLM evaluation cases, and the drift
  check (statistic and threshold logic). Offer hints, edge cases and review;
  do not hand over finished versions unless asked. Claude builds the
  plumbing around them (loading, wiring, logging, framework code).
- Ask before adding dependencies, running anything that costs money, or
  touching cloud resources.
- Commit locally after each approved step. Never push without being asked.

## Hard rules
- Never commit data. `data/` is git-ignored. No raw rows, samples or
  screenshots of data tables anywhere in the repo.
- Never commit secrets (`.env`, keys, tokens). Use environment variables
  or Codespaces secrets.
- Data comes from a swappable loader (config-selected source). Default
  source: the M5 Forecasting dataset, downloaded by the user under
  Kaggle's rules (non-commercial use; no redistribution).
- Tests use small, made-up data, never rows copied from M5.
- No public endpoints serving model output. Run, demo, tear down.
- Never send M5 rows to the LLM, only summaries and simulated scenarios.

## Stack
Decided:
- Python, managed with uv; config in `pyproject.toml`
- ruff (lint + format), pytest, pre-commit
- polars for data, converted to NumPy for LightGBM
- Docker through the docker-in-docker devcontainer feature
- Plotting: seaborn (static), plotly (interactive)

Chosen but not yet added (each needs approval when first needed):
LightGBM (quantile), pydantic, FastAPI and uvicorn, a load-test tool,
seaborn, plotly, Gemini SDK, an embeddings route, LangGraph.

Long-term roadmap only: GitHub Actions, AWS.

## Build plan (updated 24 Dec)
Goal: a small, honest learning project that runs end to end. Before 5 Jan the scope is blocks A, B, H, C only. Stop after C.

- A: M5 loader (weekly, 1-4 week horizon), quantile LightGBM, saved model, input schema, tests
- B: FastAPI endpoint, batch job, small load test
- H: monitoring: input checks, drift check (KS or PSI, thresholds from backtest variation), rolling error against a simple baseline, one alert rule, a stated response (retrain, roll back, fall back)
- C: Dockerfile; explain image vs container
- After 5 Jan only: A2 (feature pruning), E (pricing), F-lite (document lookup and eval set), D (hierarchy). Do not start these.

## EDA rules
- EDA exists to inform the model and feature design for block A. Keep it to about one session; write findings as a short summary in words in the decisions log.
- Never commit rows, samples, plots of raw data or screenshots. Notebooks, if kept, are cleared of outputs and git-ignored.

## LLM and data rules
- Never send M5 rows or anything personal or employer-related to any LLM or external service. Synthetic data or summary numbers only.

## Dependencies
- Pre-approved: lightgbm, scipy, fastapi, uvicorn, httpx. Ask before anything else.

## Plan (revised 24 Dec)
Supersedes the 22 Dec plan. The "Build plan" section above sets the order for part 1.

Part 1, before interview 1 (active until 5 January 2027): blocks A, B, H, C only, in that order. Stop after C. Do not start part 2 unless the owner asks.

Part 2, for interview 2 if we get that far, in this order:
1. A2: feature pruning: random probe features to set an importance floor, a few backtested feature subsets, accuracy weighed against training time.
2. Sense check (owner writes the rules), then markdown pricing: fixed code picks the price on simulated demand with a stated price response, compared with a simple rule. Scenarios: base, discounts work less well, demand above forecast, low stock (no markdown). Start thin: three strategies, expected profit, one chart (simulated output only).
3. LLM step (Gemini free tier) for a retail merchandiser: recommendation, why, assumptions, what would change it, what to check. Document lookup with embeddings, plus a small evaluation set (owner writes the cases) covering the pricing scenarios. Plain Python functions; owner approval before any output.
4. Only if time: wrap the flow in LangGraph; then hierarchical reconciliation (needs more than CA_1).

Plan rules:
- The LLM explains only; it never picks a price or any other decision.
- The owner sets the price response; Claude builds the pricing framework
  and simple rule for review.
- Backtest results are kept as aggregate metrics only, never data rows.
- Only simulated or aggregate output (including charts) is ever committed.
- The Gemini key lives in `.env` or Codespaces secrets; ask before the
  first real API call, including embeddings.

## Commands
- Install: `uv sync`
- Turn on commit hooks (once per clone): `uv run pre-commit install`
- Test: `uv run pytest`
- Lint and format: `uv run ruff check .` and `uv run ruff format .`

## Decisions log
(Append dated entries as choices are made.)
- 2026-12-13: Python 3.12, with a `src/` layout.
- 2026-12-13: Commit hooks run ruff through uv, so `uv.lock` sets its version.
- 2026-12-13: `config.toml` selects the data source. `m5` means M5 files
  downloaded by the user into `data/`; `remote` is undefined for now.
- 2026-12-13: Only the top-level `/data/` folder is git-ignored, so code can
  live in a `data` subpackage.
- 2026-12-17: polars for data loading and features. Convert to NumPy for
  LightGBM; pandas only where a tool requires it.
- 2026-12-17: Develop on one store (`CA_1`). Loading all 10 stores at once
  passed 3.8 GB and was stopped, so it is not safe in the 8 GB codespace.
- 2026-12-17: The loader sorts by store, item and date, because lag features
  depend on row order.
- 2026-12-22: Plan revised in two parts (interview 1, then interview 2).
  Part 1 stops after step 4 (Dockerfile) on 5 January; pricing, LLM and
  monitoring are part 2. LangGraph is optional and last. Weekly aggregation
  (by `wm_yr_wk`) will replace the daily row order decision once built.
- 2026-12-22: Docker runs through the docker-in-docker devcontainer feature.
- 2026-12-22: Plotting with seaborn (static) and plotly (interactive); both
  are added only when first needed. Seaborn brings pandas, which is
  acceptable as "a tool requires it".
- 2026-12-22: The owner writes tests for key functions and the drift check
  (statistic and threshold logic) with Claude assisting; Claude writes the
  surrounding plumbing.
- 2026-12-22: The loader returns weekly rows (M5 `wm_yr_wk`, Saturday to
  Friday), sorted by store, item and week start, replacing the daily sort
  decision. Weeks with fewer than seven days are dropped, because the last
  M5 week is cut short. The 1-4 week horizon belongs to the target step,
  not the loader.
- 2026-12-22: Calendar features (`features.py`) come from date rules, not M5
  event names, so they also work for future weeks. Black Friday, Christmas
  and Easter each get an in-week flag and a signed weeks-to-nearest-event
  count clipped to +/- 8. Add an event by adding one entry to `EVENTS`.
- 2026-12-22: Hold-out is the final 52 weeks (starting 2015-05-23 to
  2016-05-14), to cover a full seasonal cycle. EDA and tuning use the 225
  earlier weeks only. See `docs/feature_design.md`.
- 2026-12-24: Plan resequenced. Part 1 is now A, B, H (monitoring and drift, required), C. Feature pruning (A2) moved to part 2. EDA continues but only to inform block A's model and feature design.
- 2026-12-24: EDA closed. Detail and aggregate figures are in `docs/feature_design.md`, scripts in `eda/`, charts stay local. What it decided: (1) The data is clean, and null prices occur only before launch, so an item's history starts at its first price week. Many items were already on sale when the data starts, so their history length is capped. (2) Demand is mostly steady with a heavy head: a minority of items carry most volume, and noise grows faster than Poisson as volume rises. So use quantile loss on raw units, and report the volume-weighted scaled pinball loss as the headline with the unweighted version alongside. (3) An item's recent level matters most. Autocorrelation is positive and fades slowly, the item-level yearly signal is weak, and a widening range lowers units per item. So use short lags and rolling means, not long lags. (4) The price signal is thin: promotions are rare and most cuts are permanent. Keep price features few, and do not expect the model to learn price response from M5. (5) Each annual event has only a handful of examples, so keep calendar event features few. (6) The bar to beat is the trailing 13-week empirical quantile baseline. It clearly beats a naive forecast but its intervals are too narrow, and its spread across folds feeds the drift thresholds in block H. (7) Parked until after 5 Jan: hierarchy seasonality, feature clustering, lift plots, series descriptors.
- 2026-12-24: Block A design approved. One row per item, origin T and horizon h, with features anchored at T: lags 0-3, rolling means over 4, 13 and 26 weeks, zero share and weeks since last sale, weeks of history, price for week T+h relative to the recent regular price, calendar and SNAP features of week T+h, department and category. One global LightGBM model per quantile (0.1, 0.5, 0.9) with h as a feature, trained on raw units (log1p checked once), defaults with early stopping and no tuning. Evaluated on the four existing folds against the 13-week baseline, with the hold-out run once at the end. Model files and a small metadata file go in a git-ignored folder. Per-horizon, recursive, pruning and tuning are documented alternatives, not built before 5 Jan. The owner writes the key tests (fold purge, pinball, leakage).
