> **English** · [中文](README-zh.md)

# orchidee_dgvm

A JAX reimplementation of the ORCHIDEE/STOMATE **dynamic global vegetation model
(DGVM)** vegetation-dynamics operators.

## What this is

The LPJ vegetation-dynamics tail of ORCHIDEE/STOMATE, decomposed into reusable
**leaf operators** and recomposed as a 9-stage **DGVM composition**:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

Each operator is a small, differentiable JAX function; the composition threads a
32-field shared vegetation state across them, and the same step drives a
forward model on real climate.

## Layout

```
src/orchidee_dgvm/
  pft/         ORCHIDEE per-PFT tables + shared closures
  operators/   leaf operator kernels, one module each (orchidee_fire.py, orchidee_kill.py, …)
  dynamics/    the DGVM composition (`step`) + init wiring (`setup`) + forward/spin-up drivers
  preprocessing/  real-data ingestion — regrids WorldClim climate + carbon pools (`realdata` extra)
inputs/        cached example forcings + carbon pools (2°), so the forward model runs
doc/           architecture + a one-page description per operator (doc/operators/)
tests/         smoke tests
```

## Why JAX over Fortran

| Advantage | In this repo |
|---|---|
| **Correctness** | operators are direct ports of the STOMATE subroutines; per-stage equivalence to the source Fortran is verified out-of-band (oracle build not part of this repo) |
| **Performance** | every operator is a `jax.jit`-compiled kernel — runs on CPU or GPU and vectorises across grid cells |
| **Composability** | decomposed, differentiable operators composed by an explicit, readable step (`dynamics/step.py`) instead of a monolithic Fortran composer |

## Status

This repository is a curated, presentation-focused deliverable: the DGVM
**scientific code** — operator kernels, the DGVM composition, and the forward /
spin-up drivers — with no experiment-runner or scheduling layer. Cached example
inputs (2°) ship under `inputs/`, so the forward model runs without the raw-raster
pipeline. Out of scope by design: the Fortran-oracle comparison apparatus
(maintained separately) and the raw input rasters; the carbon cycle is a
documented roadmap (below).

### Scientific scope (important)

This composition is the vegetation-**structure** tail of STOMATE. It contains no
carbon-balance machinery (photosynthesis, allocation, respiration, turnover, soil
carbon). Carbon pools are therefore initialized and *redistributed*, not
*evolved* — a full carbon cycle is a documented roadmap, not a current claim.

## Getting started

```sh
uv sync                       # create env, install deps + this package (editable)
uv run python -c "import orchidee_dgvm; print(orchidee_dgvm.__version__)"
```

GPU execution and the real-data pipeline are optional extras:

```sh
uv sync --extra gpu           # jax[cuda13]
uv sync --extra realdata      # rasterio + global-land-mask (WorldClim pipeline)
```
