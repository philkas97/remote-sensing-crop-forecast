## What and why

## How it was checked

- [ ] `uv run pytest -m "not network"` passes
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run mypy src`
- [ ] For a forecasting change: numbers with `n`, against the baselines and the crop climatology
- [ ] For a new source: endpoint and parameters recorded in `docs/research/data-sources.md`
