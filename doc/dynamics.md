> **English** · [中文](dynamics-zh.md)

# ORCHIDEE DGVM-STOMATE composition

The JAX composition of the LPJ vegetation-dynamics tail of STOMATE — 9 CALL sites
over 7 unique leaf operators, in execution order:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

## What's here

| Module | Role |
|---|---|
| `state.py` | the shared-state schema — the 32-field `ModelState` dataclass, `default_initial_state`, and `default_forcings`. Contract: `state_contract.md`. |
| `step.py` | the DGVM composition itself — imports each leaf kernel (`orchidee_dgvm.operators.orchidee_<name>`) and threads the shared state across the 9 stages. `step(state, forcings) -> state` is the pure composition; it returns the final state. |
| `setup.py` | `make_inputs` — assembles the initial state + boundary forcings (synthetic defaults overlaid with the real preprocessed data). |
| `driver.py` | the experiment driver — `run(...)` assembles inputs (via `setup`), then advances the model: a fixed number of days (forward), or until equilibrium (`until_converged=True`, with a per-year trajectory). A forward run and a spin-up are the same `run`, two stopping rules. |

The layering mirrors an ESM run: **`state` (initial conditions) → `step` (the
model, one day) → `driver` (input setup + the time loop + the run)**. A forward
run and a spin-up are the *same* `driver.run` under two stopping rules — a fixed
number of days vs. integration to equilibrium — not separate models; spin-up is a
run *mode*, not a second model.

The real-data ingestion (regridding WorldClim climate + observational carbon pools
onto the model land vector) lives in the sibling `orchidee_dgvm.preprocessing`
package. The cached example inputs in `inputs/` let the forward driver run on the
core deps alone (`jax`, `numpy`); the `realdata` extra (`rasterio`, …) is needed
only to *rebuild* those caches from the raw rasters.

## Shared state

Every stage reads and writes a single `ModelState` pytree carrying all 32 fields.
`step` returns the final state after all 9 stages; there are no per-stage
intermediate snapshots. `state_contract.md` is the authoritative contract (entry
state, per-stage write surface, dtypes). The boundary forcings are a plain dict
supplied at call time. Booleans (`PFTpresent`, `senescence`) ride on the wire as
float64 0/1.

## Scope

This composition computes vegetation **structure**, not a carbon balance — no
photosynthesis, allocation, respiration, turnover, or soil carbon (see the
repository README). Correctness was established out-of-band against a source-built
Fortran oracle; that oracle apparatus is maintained separately and is not part of
this deliverable.
