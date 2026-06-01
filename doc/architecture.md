# Architecture

This document orients a reader in the `orchidee_dgvm` codebase: first the runtime
model (how computations are named, scheduled, and recorded), then the scientific
composition (how the vegetation-dynamics operators form a chain).

## Two ideas, kept separate

The codebase separates **what is computed** — a library of named operators — from
**how a study is scheduled** — a declarative recipe over a parameter grid. The
operators live in code under `src/orchidee_dgvm/`; the recipes live as JSON under
`executions/`. Crucially, nothing about tolerance, pass/fail, or "experiment
kind" is baked into either: interpretation is a separate, stateless layer
(`src/orchidee_dgvm/analysis/`). This keeps the units of computation reusable and
the judgement about them explicit.

## The runtime model: Atom → Execution → Run

Defined in `framework/schemas.py`; executed by `framework/runner.py`.

| Layer | Definition |
|---|---|
| **Atom** | A named importable callable (`"module:attr"`) taking kwargs and returning `dict`. The unit of computation. JAX kernels, Fortran-subprocess wrappers, and benchmark loops are all Atoms. |
| **Step** | One scheduled Atom invocation: `bind`s the callable's kwargs (literals or `"$param.X"` references) and declares which return-dict keys to land as `OutputSpec`s. |
| **Execution** | A recipe: schedule a list of Steps over the Cartesian product of a parameter grid. A runtime object, *not* a scientific "case". |
| **Run** | One invocation of the runner over a set of Executions; carries intent (which Executions, what overrides) and record (a `StepRecord` per invocation). Persisted as `run.json`. |

The runner is deliberately dumb: resolve the parameter grid, import each Atom by
its callable string, invoke it with bound kwargs, serialize the declared outputs
to disk, append a record. It never compares outputs or decides pass/fail. That is
the job of `analysis/`, whose functions take tolerance and statistics as
*arguments*, never read them from a schema field.

## The package map

```
src/orchidee_dgvm/
  framework/   Atom / Execution / Run engine — codebase-agnostic, ~4 small modules
  pft/         ORCHIDEE per-PFT tables (SLA, ext_coeff, natural/tree masks …) + closures
  operators/   the leaf vegetation-dynamics operators (one directory each)
  chain/       the composed DGVM-STOMATE chain + forward / spin-up drivers
  analysis/    stateless interpreters over landed artifacts (performance, geomap)
executions/    declarative experiment recipes (parameter grids over the operators)
doc/           this document + framework-layer reference docs (doc/framework/)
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
kernel and routes the shared state, rather than re-implementing a monolithic
composer.

The same operators serve two uses from one composition (`chain/route_chain`):

- **Equivalence** — drive synthetic seeded inputs through both the JAX route and a
  source-built Fortran oracle, and diff per stage and field. (Correctness.)
- **Forward model** — overwrite a handful of observable forcings with real
  WorldClim climate and run the chain as a global land-surface model
  (`chain/jax_route_real.py`, `chain/jax_route_spinup.py`). (Application.)

## The operator pattern

Every operator under `operators/<name>/` follows the same shape:

| File | Role |
|---|---|
| `jax_op.py` | the JAX kernel: a typed `Inputs` dataclass + a jitted entry point |
| `sampler.py` | draws shape/dtype-correct inputs for the operator |
| `oracle.py` | subprocess wrapper that runs the operator's Fortran twin (for equivalence) |
| `*.json` | Atom declarations (`name`, `callable`, `description`) for `jax_op` / `oracle` / `sampler` |
| `README.md` | what the operator computes and its shared-state I/O |

This repeatability is the point: a reviewer who understands one operator
understands all of them, and the chain is "just" their composition.

## Scope and deferred increments

This chain computes vegetation **structure**, not a carbon balance — there is no
photosynthesis, allocation, respiration, turnover, or soil-carbon machinery, so
carbon pools are initialized and redistributed rather than evolved. A full carbon
cycle is a documented roadmap.

By design, the following are deferred to later increments and are **not** in this
layout snapshot: the Fortran build apparatus (operator `source/` trees, build
scripts, the chain workbench bundle that produce the oracle binaries), the
real-data input pipeline's actual datasets, and executed benchmark numbers. The
Python wrappers that *call* those binaries are present (in `operators/*/oracle.py`
and `chain/oracle.py`) so the verification design is visible; they become runnable
when the build apparatus is reintroduced.
