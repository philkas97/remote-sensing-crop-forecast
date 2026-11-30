# Contributing

Thanks for looking. This is a research codebase with a few hard rules, because the
failure mode it guards against is not a crash — it is a result that looks good and
means nothing.

## Setup

```bash
uv sync --all-extras                 # Python 3.11+, creates .venv
cd frontend && npm install           # web app, Node 20+
```

## Before you open a pull request

```bash
uv run pytest -m "not network"       # offline unit tests
uv run ruff check --fix . && uv run ruff format .
uv run mypy src                      # strict
cd frontend && npm run lint && npm run build
```

`uv run pytest -m network` hits the live public APIs and loads the TiRex-2 weights.
Run it when you touch a source adapter or the model wrapper; CI does not.

## The rules that matter

[AGENTS.md](AGENTS.md) is the full list — it is written for coding agents and humans
alike. The short version:

- **Every external call goes through the cache** (`cache.py`). The data sources are
  free public services with undocumented rate limits.
- **Never invent an endpoint or parameter.** Verify it with a real request and record
  it in [docs/research/data-sources.md](docs/research/data-sources.md).
- **Convert units at the source boundary.** Everything above `sources/` is SI.
- **Never report a forecaster without its baselines** — persistence, and for a
  season forecast the crop's own climatology. Report `n` next to every number,
  split by season and site (never at random), and fit scalers on the context only.
- **Keep the attributions.** AMA crop data is CC BY 4.0, BFW eBOD CC BY 3.0, and
  Copernicus requires a notice on derived products. Anything user-facing carries them.
- Type-annotate everything. German is fine in domain terms (Schlag, Kulturart);
  identifiers stay English.

## Where things go

| Change | Place |
|---|---|
| A new data source | `src/remote_sensing_crop_forecast/sources/`, returning `models.py` types |
| A new index or canopy variable | `indices.py` / `biophysical.py` (pure functions) |
| A new crop calendar | `forecast/crops.py`, then `scripts/crop_backtest.py` |
| A new forecaster | `forecast/`, scored with `forecast/evaluate.py` against the baselines |
| A decision worth remembering | an ADR in `docs/adr/` |
| An experiment and its numbers | `docs/research/` |
