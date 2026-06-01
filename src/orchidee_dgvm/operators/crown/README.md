# orchidee.crown

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE crown`
(`src_stomate/lpj_crown.f90`, transcribed verbatim into the round-005
chain probe at `probe_chain.F90:1325-1363`). Pure-geometry pipe-model
update: for each natural-tree PFT slot, where `PFTpresent .AND.
woodmass_ind > min_stomate`, compute `dia`, `height`, `cn_ind`; for each
grass slot, set `cn_ind = 1` wherever `PFTpresent`. This directory
packages three atoms — sampler, JAX op, Fortran oracle — that share a
deterministic input draw and emit a common 2-port output surface. The
equivalence Execution is declared at
`executions/orchidee-crown-equivalence.json`.

## Files

```
source/                          # Fortran probe (extracted from round-005)
  probe_crown.F90                # closure module + ipslerr_stub module +
                                 # lpj_crown module + io module + PROGRAM
                                 # driver. Single compilation unit.
  build.sh                       # zero separate stubs; the in-file
                                 # ipslerr_stub satisfies the one external
                                 # call. Writes ../build/oracle_crown.
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_crown                   # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # ASCII-stdin wire encoder (used by
                                 # oracle.py only). Not exposed as an atom.

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_crown
oracle.json                      # atom declaration

__init__.py                      # empty (proper Python package)
```

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int = 0) -> dict[str, Any]`. They
are pure modulo the oracle's subprocess call; re-invocation with the
same triple reproduces the same dict bit-for-bit (`numpy.random.default_rng`
PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.crown.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.crown.jax_op`  | 2 ndarrays, one per mutated port (`cn_ind`, `height`) |
| `orchidee.crown.oracle`  | 2 ndarrays, one per mutated port (`cn_ind`, `height`) |

### Mode table

Crown is pure geometry with a clean 7-port signature. There are **no
per-case mode flags** — both `ok_dgvm` and `lpj_gap_const_mort` are
PARAMETER values baked into the closure (pinned to the standard
DGVM-on configuration; the `IF (.NOT. ok_dgvm .AND. lpj_gap_const_mort)`
check is suppressed). The `_MODES` table has a single row:

| `mode_index` | `probe_id` | notes |
|:-:|:-:|:--|
| 0 | `crown.p01` | sole mode; `mode_index` exists for shim symmetry with sibling atoms |

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`. `npts` is
runtime-generic. The sampler structures `woodmass_ind` so ~30% of cells
per natural-tree PFT slot fall below `min_stomate` (the no-pipe branch),
exercising both arms of the tree-branch WHERE mask.

### Port surface

#### INTENT(in) (4 ports)

| port | shape | dtype | meaning |
|------|-------|-------|---------|
| `PFTpresent`   | (npts, nvm)                  | bool    | PFT-presence mask |
| `ind`          | (npts, nvm)                  | float64 | number of individuals (body-inactive: read only by `ipslerr_p` paths) |
| `biomass`      | (npts, nvm, nparts, nelements) | float64 | biomass (body-inactive: source signature port, not consumed by body) |
| `woodmass_ind` | (npts, nvm)                  | float64 | per-individual woodmass (drives the pipe-model dia) |

#### INTENT(inout) (2 ports)

| port | shape | dtype | mutation status |
|------|-------|-------|-----------------|
| `veget_cov_max` | (npts, nvm) | float64 | **body-inactive** — declared INOUT but never written |
| `height`        | (npts, nvm) | float64 | body-active — overwritten by the pipe model for natural-tree PFTs |

#### INTENT(out) (1 port)

| port | shape | dtype | notes |
|------|-------|-------|-------|
| `cn_ind` | (npts, nvm) | float64 | initialised to zero, then set by the body |

### Output surface (2 ports, mutated only)

The JAX op and Fortran probe both emit `(cn_ind, height)`. The Fortran
signature also declares `veget_cov_max` as INTENT(inout), but the body
never writes to it (body-inactive INOUT, mirrors the kill probe's
treatment of body-inactive INTENT(in) `lai`); it is **dropped from the
on-wire output surface** so the two implementations agree on the
minimal mutated set.

### Intentionally-absent ports

* `veget_cov_max` — body-inactive INTENT(inout); read from the wire by
  the probe (it is still in the F90 dummy arg list) but not emitted on
  stdout. The JAX op leaves it untouched.

## Building the oracle

```bash
cd atoms/orchidee/crown/source
bash build.sh
```

Lands at `atoms/orchidee/crown/build/oracle_crown`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/`
directory.

### Prerequisites

* **gfortran** — the original chain probe was pinned to Homebrew GCC
  15.2.0_1 (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — `probe_crown.F90` is a single compilation
  unit. The one external call in the crown body (`ipslerr_p`) is
  satisfied by an in-file stub module that errors out unconditionally
  (no execution path in the default DGVM-on closure should reach it).

### Platform note

The oracle binary is built per-host; the `build/` directory is
gitignored at the repo root via `atoms/**/build/`. On a host without
gfortran, the oracle atom's `run()` raises `FileNotFoundError`.

## Probe assertions

* `npts > 0` (probe aborts via
  `ERROR STOP 'probe_crown: nonpositive npts'`).
* `n_cases` integer is the first stdin token (any I/O short-read aborts
  via `ERROR STOP 'probe_crown: short stdin'`).
* `ipslerr_p` is unreachable under the default closure (ok_dgvm=.TRUE.,
  all natural-tree PFTs); if the body somehow reaches it the in-file
  stub `ERROR STOP`s with a diagnostic.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.crown.sampler import run as sample
draw = sample(seed=0, npts=8, mode_index=0)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.crown.jax_op import run as jax_run
out = jax_run(seed=0, npts=8, mode_index=0)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_crown)
from atoms.orchidee.crown.oracle import run as oracle_run
out = oracle_run(seed=0, npts=8, mode_index=0)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×3×1 = 12-point
grid declared at `executions/orchidee-crown-equivalence.json`.
Comparison and tolerance live in caller code, not in the atom or
schema:

```python
from framework.schemas import Run
from framework.analysis import (
    pair_artifacts, load_artifact, per_field_diff, apply_tolerance,
)

run = Run.model_validate_json((ROOT / "runs/.../run.json").read_text())
for point, jax_paths, oracle_paths in pair_artifacts(
    run, "orchidee-crown-equivalence", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    passed = apply_tolerance(diffs, atol=1e-12, rtol=1e-12)
    print(point, "PASS" if passed else "FAIL", diffs)
```

The `(atol=1e-12, rtol=1e-12)` settings reflect crown's pure-geometry
character (no branch ambiguity, no chained reductions); the framework
does not impose them.

## Provenance

Extracted from the `experiments-rebuild` task dispatch:

* Fortran source: `resources/explorations/v1-archived/K-operator-
  composition/rounds/round-005/outputs/composition/probe_chain.F90`
  lines 1325-1363 (SUBROUTINE crown).
* JAX op: `resources/explorations/v1-archived/K-operator-composition/
  rounds/round-005/outputs/composition/jax_composer.py:1187-1216`
  (`_crown_full_state`), refactored to take typed Inputs / return
  typed Outputs instead of a full ChainState.
* Closure constants: lifted from `jax_composer.py:163-260`
  (PIPE_DENSITY, PIPE_TUNE1..3, PIPE_TUNE_EXP_COEFF, MAXDIA, NATURAL,
  IS_TREE).

The chain composer's `_load_bundle("crown", R001)` indirection is not
vendored — the standalone op is built from the extracted body
directly.
