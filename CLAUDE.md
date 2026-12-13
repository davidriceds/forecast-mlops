Read CLAUDE.md. We're doing milestone 0 (setup), one step at a time.
Before each step, explain what you're doing, why, and how it fits the
repo. Wait for my OK before moving on. Steps:
1. uv init in this existing repo (Python 3.12). Walk me through each
   section of pyproject.toml.
2. Add dev dependencies: ruff, pytest, pre-commit.
3. Configure ruff in pyproject.toml; explain the choices.
4. Add a pre-commit config that runs ruff; explain what hooks are.
5. Create a src/forecast_mlops package and a tests/ folder with one
   trivial passing test; explain how pytest finds it.
6. Stub a data loader with a config-selected source. Download nothing.
7. Make sure .gitignore contains data/, .env and mlruns/.
Commit after each step with a clear message. Do not push.
