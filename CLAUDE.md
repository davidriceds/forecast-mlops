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

## Hard rules
- Never commit data. `data/` is git-ignored. No raw rows, samples or
  screenshots of data tables anywhere in the repo.
- Never commit secrets (`.env`, keys, tokens). Use environment variables
  or Codespaces secrets.
- Data comes from a swappable loader (config-selected source). Default
  source: the M5 Forecasting dataset, downloaded by the user under
  Kaggle's rules (non-commercial use; no redistribution).
- No public endpoints serving model output. Run, demo, tear down.

## Stack (decided so far)
- Python, managed with uv; config in `pyproject.toml`
- ruff (lint + format), pytest, pre-commit
- Later: LightGBM (quantile), FastAPI, Docker, GitHub Actions, AWS

## Milestones
0 setup, 1 model and package, 2 tracking, 3 serve, 4 containerise and CI,
5 deploy, 6 monitor, 7 release and rollback, 8 scheduled retrain,
9 README and runbook, 10 optional Terraform.

## Commands
(Add as they are built: install, test, lint, run.)

## Decisions log
(Append dated entries as choices are made.)