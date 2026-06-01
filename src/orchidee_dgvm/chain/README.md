# ORCHIDEE DGVM-STOMATE chain

The JAX composition of the LPJ vegetation-dynamics tail of STOMATE — 9 CALL sites
over 7 unique leaf operators, in execution order:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

## What's here

| Module | Role |
|---|---|
| `sampler.py` | the shared-state schema — the 32-field `ChainState` and a deterministic seeded entry draw. Contract: `shared_state.md`. |
| `jax_route.py` | the chain itself — imports each leaf kernel (`orchidee_dgvm.operators.op_<name>`) and threads the shared state across the 9 stages. `route_chain(...)` is the pure composition. |
| `jax_route_real.py` | forward driver — overwrites a handful of observable forcings with real WorldClim climate and runs one model day. |
| `jax_route_spinup.py` | forward driver — iterates the chain to a vegetation-structure equilibrium. |
| `forcing_real.py`, `pools_real.py`, `_pools_regrid_*.py` | the real-input pipeline (regrid + map observations onto `ChainState`); needs the `realdata` extra. |
| `bench_jax.py` | wall-clock benchmark of `route_chain` (latency / throughput). |

## Shared state

Every stage reads and writes a single dict-of-arrays keyed by the 32 `ChainState`
field names. `shared_state.md` is the authoritative contract (entry state, per-stage
field sets, dtypes). Booleans (`PFTpresent`, `senescence`) ride on the wire as
float64 0/1.

## Scope

This chain computes vegetation **structure**, not a carbon balance — no
photosynthesis, allocation, respiration, turnover, or soil carbon (see the
repository README). Correctness was established out-of-band against a source-built
Fortran oracle; that oracle apparatus is maintained separately and is not part of
this deliverable.
