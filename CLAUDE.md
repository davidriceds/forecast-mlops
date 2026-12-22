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

## Milestones
Current: 0 is done. Following the plan below, at part 1, step 1
(milestone 1).

0 setup, 1 model and package, 2 tracking, 3 serve, 4 containerise and CI,
5 deploy, 6 monitor, 7 release and rollback, 8 scheduled retrain,
9 README and runbook, 10 optional Terraform.

## Plan (revised 2026-12-22)
Takes priority over the milestone order above until it's done. The
milestones remain the long-term roadmap; everything not listed here waits
(tracking, CI, deploy, AWS, full monitoring, Terraform).

The plan has two parts, matching the interview stages. Focus on closing the
gaps for interview 1 first; move on to part 2 only when part 1 is done.

Part 1, before interview 1 (active until 5 January 2027): steps 1-4 only.
Stop after step 4. Do not start part 2 unless the owner asks.
1. Milestone 1: M5 loader (aggregate to weekly, 1-4 week horizon),
   quantile LightGBM, saved model, input schema, tests.
2. Feature pruning: random probe features to set an importance floor, a
   few backtested feature subsets, accuracy weighed against training time.
3. Milestone 3: FastAPI service, batch job, small load test. Local only.
4. Dockerfile, taught step by step (images and containers). Local only: no
   registry push, no CI.

Part 2, for interview 2 if we get that far:
5. Sense check (owner writes the rules), then markdown pricing: fixed code
   picks the price on simulated demand with a stated price response,
   compared with a simple rule. Scenarios: base, discounts work less well,
   demand above forecast, low stock (no markdown). Start thin: three
   strategies, expected profit, one chart (simulated output only).
6. LLM step (Gemini free tier) for a retail merchandiser: recommendation,
   why, assumptions, what would change it, what to check. Document lookup
   with embeddings, plus a small evaluation set (owner writes the cases)
   covering the pricing scenarios. Plain Python functions; owner approval
   before any output.
7. Small local monitoring check: input checks, drift check with thresholds
   from backtest variation, rolling error against a baseline, one alert
   rule (logs a flag), a stated response.
8. Only if time: wrap the flow in LangGraph; then hierarchical
   reconciliation (needs more than CA_1).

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
