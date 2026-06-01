# orchidee_dgvm

A JAX reimplementation of the ORCHIDEE/STOMATE **dynamic global vegetation model
(DGVM)** vegetation-dynamics operators, with verifiable equivalence to the source
Fortran.

## What this is

The LPJ vegetation-dynamics tail of ORCHIDEE/STOMATE, decomposed into reusable
**leaf operators** and recomposed as a 9-stage **chain**:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

Each operator is a small, differentiable JAX function; the chain threads a
32-field shared vegetation state across them. The same operators that run as a
synthetic equivalence test against Fortran also drive a forward model on real
climate.

## Layout

```
src/orchidee_dgvm/
  framework/   Atom / Execution / Run scheduling engine (codebase-agnostic)
  pft/         ORCHIDEE per-PFT tables + shared closures
  operators/   leaf vegetation-dynamics operators (fire, kill, gap, light,
               establish, crown, cover  +  carbon-cycle roadmap operators)
  chain/       the composed DGVM-STOMATE chain + forward / spin-up drivers
  analysis/    stateless interpreters over landed artifacts (performance, geomap)
executions/    declarative experiment recipes (parameter grids over the operators)
doc/           architecture + framework-layer reference docs
tests/         smoke tests
```

## Why JAX over Fortran

| Advantage | In this repo |
|---|---|
| **Correctness** | per-operator + whole-chain equivalence vs source-built Fortran oracles |
| **Performance** | GPU execution + throughput scaling (benchmark harness) |
| **Composability** | decomposed, differentiable operators threaded by a tiny schema-driven engine |

## Status

This repository is being assembled as a curated, presentation-focused
deliverable. **Current increment: standard-package layout.** The JAX side and the
runtime are in place and importable. Deferred to later increments (by design):
the Fortran build apparatus (oracle binaries), the real-data input pipeline, and
executed benchmark numbers.

### Scientific scope (important)

This chain is the vegetation-**structure** tail of STOMATE. It contains no
carbon-balance machinery (photosynthesis, allocation, respiration, turnover, soil
carbon). Carbon pools are therefore initialized and *redistributed*, not
*evolved* — a full carbon cycle is a documented roadmap, not a current claim.

## Getting started

```sh
uv sync                       # create env, install deps + this package (editable)
uv run python -c "import orchidee_dgvm; print(orchidee_dgvm.__version__)"
```

GPU, real-data, and plotting dependencies are optional extras:

```sh
uv sync --extra gpu           # jax[cuda13]
uv sync --extra realdata      # rasterio + global-land-mask (WorldClim pipeline)
uv sync --extra viz           # matplotlib (geomap)
```
