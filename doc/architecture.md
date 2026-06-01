> **English** · [中文](architecture-zh.md)

# Architecture

This document orients a reader in the `orchidee_dgvm` codebase — a JAX
re-implementation of the ORCHIDEE / STOMATE dynamic global vegetation model
(DGVM) operators and the composition that assembles them into an offline
land-surface run. The repository is **the scientific code itself**: operator
kernels, the per-PFT constants they share, and the step that threads a
vegetation state across them. There is deliberately no experiment-runner or
scheduling layer — the code is the simulation, not a harness for it.

## The package map

```
src/orchidee_dgvm/
  pft/         ORCHIDEE per-PFT tables (SLA, ext_coeff, natural/tree masks …) + closures
  operators/   leaf operator kernels, one module each (orchidee_<name>.py)
  dynamics/       the DGVM-STOMATE composition (`step`) + the experiment `driver` (run)
doc/           this document + a one-page description per operator (doc/operators/)
tests/         JAX-free smoke tests
```

## The scientific composition: the DGVM step

The DGVM composition is the LPJ vegetation-dynamics tail of STOMATE — 9 CALL
sites over 7 unique operators, in execution order:

```
fire → kill('fire') → gap → kill('gap') → light → kill('light') → establish → crown → cover
```

It threads a single **32-field shared vegetation state** (`ModelState`, authored
in `dynamics/state.py`) across the stages: disturbance (fire) → mortality filtering
(kill) → density self-thinning (gap) → light competition (light) → recruitment
(establish) → allometry (crown) → carbon-conserving cover rescale (cover).
`dynamics/step.py` is a thin orchestrator — it imports each operator's JAX
kernel (`Inputs` + `JITTED_OP`) and routes the shared state, rather than
re-implementing a monolithic composer. The pure composition is `step(...)`.

## The operator pattern

Each operator is a single self-contained kernel module plus a one-page
description — the same shape for all twelve:

| File | Role |
|---|---|
| `operators/orchidee_<name>.py` | the JAX kernel: a typed `Inputs` dataclass, the numerical body, and a jitted entry point `JITTED_OP` |
| `doc/operators/<name>.md` | what the operator computes and its shared-state inputs / outputs |

This repeatability is the point: a reviewer who understands one operator
understands all of them, and the step is "just" their composition.

## The simulation drivers

The DGVM step is driven as an offline land-surface model:

- `dynamics/step.py` — `step(...)`: one pass of the 9-stage composition (one model day).
- `dynamics/driver.py` — `run(...)`: assemble real-data inputs (via `setup.make_inputs`),
  then advance the model — a fixed number of days (a forward run) or until a
  vegetation-structure equilibrium (`until_converged=True`, with a relaxation trajectory).
- `dynamics/setup.py` — `make_inputs(...)`: overlay real WorldClim climate (and optionally
  the observational carbon pools) onto the synthetic seeded initial state + forcings.
- `orchidee_dgvm/preprocessing/` — the real-input pipeline: regrid observations and map
  them onto `ModelState` (needs the `realdata` extra).
- `dynamics/state.py` — the `ModelState` schema (the 32 fields) and a deterministic
  seeded entry-state draw for fields without an observational source.
- `dynamics/state_contract.md` — the authoritative per-stage state contract.

## Scope

This composition computes vegetation **structure**, not a carbon balance — there
is no photosynthesis, allocation, respiration, turnover, or soil-carbon machinery,
so carbon pools are initialized and redistributed rather than evolved. A full
carbon cycle is a documented roadmap.

Correctness of each operator against the source Fortran was established
out-of-band (a source-built Fortran oracle, diffed per stage and field); that
apparatus is maintained separately and is not part of this deliverable, whose
purpose is to present the DGVM code structure. The real-input datasets and any
executed benchmark numbers are likewise out of scope for this snapshot.
