# orchidee.season

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE season`
(`src_stomate/stomate_season.f90:168-1478`, with the embedded
`downward_solar_flux` helper at `src_global/solar.f90:288-596`, at ORCHIDEE
monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory
packages three atoms — sampler, JAX op, Fortran oracle — that share a
deterministic input draw and emit a common 39-port output surface. The
equivalence Execution is declared at
`executions/orchidee-season-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stubs (vendored from
  probe_season.F90               # contract-stress-test round-002, unchanged)
  ioipsl_para_stub.F90
  xios_orchidee_stub.F90
  build.sh                       # writes ../build/oracle_season
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_season                  # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_season
oracle.json                      # atom declaration

__init__.py                      # empty (proper Python package)
```

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int) -> dict[str, Any]`. They are pure
modulo the oracle's subprocess call; re-invocation with the same triple
reproduces the same dict bit-for-bit (`numpy.random.default_rng` PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.season.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.season.jax_op`  | 39 ndarrays, one per output port |
| `orchidee.season.oracle`  | 39 ndarrays, one per output port |

`mode_index` selects the `LastTsYear` year-boundary toggle (the only
sampler-swept mode dimension; `firstcall_season`, `ok_stomate`, `ok_dgvm` are
pinned to the deployment defaults):

| `mode_index` | `probe_id`      | `last_ts_year` |
|:-:|:-:|:-:|
| 0 | `season.lty0`   | False |
| 1 | `season.lty1`   | True  |

Pinned shape axes: `nvm=13`, `nslm=11`, `nparts=8`, `nelements=1`. The Fortran
probe driver aborts via `ERROR STOP 2` if `nvm_in /= nvm` or `nslm_in /= nslm`
on the per-case header.

### The `nslm=11` axis — unique among the rebuilt atomic operators

`season` is the only one of the 8 atomic operators currently rebuilt that
carries the `nslm` (soil-moisture-level) axis. It appears on four ports:

| Port | Shape | Direction |
|------|-------|-----------|
| `tsoil_daily`   | `(npts, nslm)` | INTENT(in)    |
| `soilhum_daily` | `(npts, nslm)` | INTENT(in)    |
| `tsoil_month`   | `(npts, nslm)` | INTENT(inout) |
| `soilhum_month` | `(npts, nslm)` | INTENT(inout) |

The sampler emits these at `nslm=11` (CWRR deployment value,
`vertical_soil_var.f90:34`). The ASCII distributor flattens them
column-major, the probe READs them with `rd2(_, npts, nslm)`, and the oracle
wrapper reshapes the marker-delimited stdout sections back to `(npts, nslm)`
with `order="F"`. The JAX op carries `nslm` as a `.shape`-derived runtime
axis (it is never indexed by a Python-static loop in the body).

### Other shape wrinkles vs `establish`

- **Output count**: 39 ports (vs `establish`'s 9). One INTENT(out)
  (`herbivores`) + 37 INTENT(inout) array ports + 1 scalar INTENT(inout)
  (`tau_longterm`). `tau_longterm` is emitted as a rank-0 array (`()`).
- **`gdd_init_date`**: shape `(npts, 2)` — a half-day-of-year + sentinel
  pair. Listed in `OUTPUT_PORTS` and reshaped column-major with `n2=2`.
- **Inputs pytree size**: 14 INTENT(in) + 37 INTENT(inout) array ports + 3
  scalars + `begin_leaves` bool ports. ~52 JAX-traced leaves. The JIT
  compile of the body (~1166 LoC, the largest atomic operator on `main`)
  takes noticeably longer on first invocation than `establish` — expect
  several seconds on a cold cache for the first run; subsequent runs hit
  the JAX persistent compilation cache.

## Building the oracle

```bash
cd atoms/orchidee/season/source
bash build.sh
```

Lands at `atoms/orchidee/season/build/oracle_season`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/` directory.
The probe source is ~1432 LoC (the largest among the 8 atomic operators on
`main`); compile time on Homebrew gfortran 15.2.0 is a few seconds longer
than the smaller probes, but the same `-O2` flag set lands a clean binary.

### Prerequisites

* **gfortran** — pinned to Homebrew GCC 15.2.0_1 (gfortran 15.2.0). Other
  versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe uses only stubs for `ioipsl_para`
  (parallel I/O) and `xios_orchidee` (XIOS output), both vendored.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.season.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=1)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.season.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=1)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_season)
from atoms.orchidee.season.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=1)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4x4x2 = 32-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/season/sampler.json",
        "atoms/orchidee/season/jax_op.json",
        "atoms/orchidee/season/oracle.json",
    ))
}
executions = {
    "orchidee-season-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-season-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-season-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-season-equivalence-demo",
    executions=["orchidee-season-equivalence"],
    parameter_overrides={
        "orchidee-season-equivalence": {
            "seed": [0], "npts": [1], "mode_index": [0],
        }
    },
)
execute_run(run, atoms=atoms, executions=executions)
```

## Analysis pattern

Comparison and tolerance live in caller code, not in the atom or schema:

```python
from framework.schemas import Run
from framework.analysis import (
    pair_artifacts, load_artifact, per_field_diff, apply_tolerance,
)

run = Run.model_validate_json((ROOT / "runs/.../run.json").read_text())
for point, jax_paths, oracle_paths in pair_artifacts(
    run, "orchidee-season-equivalence", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    passed = apply_tolerance(diffs, atol=1e-12, rtol=1e-12)
    print(point, "PASS" if passed else "FAIL", diffs)
```

The `(atol=1e-12, rtol=1e-12)` settings match the contract-stress-test
round-001 verification configuration; the framework does not impose them.

## Provenance

Vendored from `main` branch (commit at task dispatch):

* Fortran source:
  `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/season/`
* Sampler + distributor:
  `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/season/`
* JAX op:
  `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/season/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above.
