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
Current: 0 is done; 1 is next.

0 setup, 1 model and package, 2 tracking, 3 serve, 4 containerise and CI,
5 deploy, 6 monitor, 7 release and rollback, 8 scheduled retrain,
9 README and runbook, 10 optional Terraform.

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
