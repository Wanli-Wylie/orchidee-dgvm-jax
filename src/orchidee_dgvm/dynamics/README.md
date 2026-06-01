# ORCHIDEE DGVM-STOMATE composition

The JAX composition of the LPJ vegetation-dynamics tail of STOMATE — 9 CALL sites
over 7 unique leaf operators, in execution order:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

## What's here

| Module | Role |
|---|---|
| `state.py` | the shared-state schema — the 32-field `ChainState` dataclass, `default_initial_state`, and `default_forcings`. Contract: `state_contract.md`. |
| `step.py` | the DGVM composition itself — imports each leaf kernel (`orchidee_dgvm.operators.orchidee_<name>`) and threads the shared state across the 9 stages. `step(state, forcings) -> state` is the pure composition; it returns the final state. |
| `forward.py` | forward driver — overwrites a handful of observable forcings with real WorldClim climate and runs one model day. |
| `spinup.py` | spin-up driver — iterates the step to a vegetation-structure equilibrium. |
| `setup.py` | `build_real_inputs` — assembles the initial state + boundary forcings (synthetic defaults overlaid with the real preprocessed data); shared by both drivers. |

The real-data ingestion (regridding WorldClim climate + observational carbon pools
onto the model land vector) lives in the sibling `orchidee_dgvm.preprocessing`
package. The cached example inputs in `inputs/` let the forward driver run on the
core deps alone (`jax`, `numpy`); the `realdata` extra (`rasterio`, …) is needed
only to *rebuild* those caches from the raw rasters.

## Shared state

Every stage reads and writes a single `ChainState` pytree carrying all 32 fields.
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
