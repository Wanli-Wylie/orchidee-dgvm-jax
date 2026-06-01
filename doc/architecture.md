# Architecture

This document orients a reader in the `orchidee_dgvm` codebase — a JAX
re-implementation of the ORCHIDEE / STOMATE dynamic global vegetation model
(DGVM) operators and the chain that composes them into an offline land-surface
run. The repository is **the scientific code itself**: operator kernels, the
per-PFT constants they share, and the chain that threads a vegetation state
across them. There is deliberately no experiment-runner or scheduling layer — the
code is the simulation, not a harness for it.

## The package map

```
src/orchidee_dgvm/
  pft/         ORCHIDEE per-PFT tables (SLA, ext_coeff, natural/tree masks …) + closures
  operators/   leaf operator kernels, one module each (orchidee_<name>.py)
  chain/       the DGVM-STOMATE chain composition + forward / spin-up drivers
doc/           this document + a one-page description per operator (doc/operators/)
tests/         JAX-free smoke tests
```

## The scientific composition: the DGVM chain

The chain is the LPJ vegetation-dynamics tail of STOMATE — 9 CALL sites over 7
unique operators, in execution order:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

It threads a single **32-field shared vegetation state** (`ChainState`, authored
in `chain/sampler.py`) across the stages: disturbance (fire) → mortality filtering
(kill) → density self-thinning (gap) → light competition (light) → recruitment
(establish) → allometry (crown) → carbon-conserving cover rescale (cover).
`chain/jax_route.py` is a thin orchestrator — it imports each operator's JAX
kernel (`Inputs` + `JITTED_OP`) and routes the shared state, rather than
re-implementing a monolithic composer. The pure composition is `route_chain(...)`.

## The operator pattern

Each operator is a single self-contained kernel module plus a one-page
description — the same shape for all twelve:

| File | Role |
|---|---|
| `operators/orchidee_<name>.py` | the JAX kernel: a typed `Inputs` dataclass, the numerical body, and a jitted entry point `JITTED_OP` |
| `doc/operators/<name>.md` | what the operator computes and its shared-state inputs / outputs |

This repeatability is the point: a reviewer who understands one operator
understands all of them, and the chain is "just" their composition.

## The simulation drivers

The chain is driven as an offline land-surface model:

- `chain/jax_route.py` — `route_chain(...)`: one pass of the 9-stage chain (one model step).
- `chain/jax_route_real.py` — overwrite a handful of observable forcings with real
  WorldClim climate and run a single model day.
- `chain/jax_route_spinup.py` — iterate the chain to a vegetation-structure equilibrium.
- `chain/forcing_real.py`, `chain/pools_real.py`, `chain/_pools_regrid_*.py` — the
  real-input pipeline: regrid observations and map them onto `ChainState` (needs the
  `realdata` extra).
- `chain/sampler.py` — the `ChainState` schema (the 32 fields) and a deterministic
  seeded entry-state draw for fields without an observational source.
- `chain/shared_state.md` — the authoritative per-stage state contract.

## Scope

This chain computes vegetation **structure**, not a carbon balance — there is no
photosynthesis, allocation, respiration, turnover, or soil-carbon machinery, so
carbon pools are initialized and redistributed rather than evolved. A full carbon
cycle is a documented roadmap.

Correctness of each operator against the source Fortran was established
out-of-band (a source-built Fortran oracle, diffed per stage and field); that
apparatus is maintained separately and is not part of this deliverable, whose
purpose is to present the DGVM code structure. The real-input datasets and any
executed benchmark numbers are likewise out of scope for this snapshot.
