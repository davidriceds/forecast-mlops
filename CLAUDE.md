# forecast-mlops

A small, production-style forecasting service built to demonstrate and
practise MLOps: tests, packaging, containers, CI/CD, deployment,
monitoring and rollback. The model is deliberately simple; the delivery
practices are the point.

## Working style (important)
- The owner is learning. Before each change, explain what you are doing,
  why, and how it fits the wider repo and MLOps picture.
- Work in small steps and small commits. Show diffs; do not batch big changes.
- Leave the core logic (tests for key functions, drift check, promotion
  logic) for the owner to write. Offer hints and review instead.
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

## Stack (decided so far)
- Python, managed with uv; config in `pyproject.toml`
- ruff (lint + format), pytest, pre-commit
- Later: LightGBM (quantile), FastAPI, Docker, GitHub Actions, AWS

## Milestones
Current: 0 is done. Following the three-week plan below, at step 1
(milestone 1).

0 setup, 1 model and package, 2 tracking, 3 serve, 4 containerise and CI,
5 deploy, 6 monitor, 7 release and rollback, 8 scheduled retrain,
9 README and runbook, 10 optional Terraform.

## Three-week plan (added 2026-12-17)
Takes priority over the milestone order above until it's done. The
milestones remain the long-term roadmap; everything not listed here waits
(tracking, CI, deploy, AWS, monitoring).
1. Milestone 1: M5 loader, quantile LightGBM, saved model, input schema,
   tests.
2. Milestone 3: FastAPI service, batch job, small load test. Local only.
3. LangGraph flow, no LLM: forecast, sense check, owner approval, output.
4. Dockerfile, taught step by step (images and containers). No CI yet.
5. Markdown pricing after the sense check. Fixed code picks the price on
   simulated demand with a stated price response, compared with a simple
   rule. Scenarios: base, discounts work less well, demand above
   forecast, low stock (no markdown).
6. LLM step (Gemini free tier) for a retail merchandiser: recommendation,
   why, assumptions, what would change it, what to check. Includes a rules
   document lookup and a small evaluation set covering the scenarios. The
   LLM explains only; it never picks the price.
7. Only if time: hierarchical reconciliation.

Plan rules:
- Never send M5 rows to the LLM, only summaries and simulated scenarios.
- The owner writes the sense-check rules and the LLM evaluation cases.
  The owner sets the price response; Claude builds the pricing framework
  and simple rule for review.
- New tools (LangGraph, Gemini SDK, pydantic) still need approval before
  being added. The Gemini key lives in `.env` or Codespaces secrets; ask
  before the first real API call.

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
