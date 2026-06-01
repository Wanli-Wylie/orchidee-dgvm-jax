# orchidee.phenology

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE phenology`
(`src_stomate/stomate_phenology.f90:169-558` driver + six per-branch onset
helpers, at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 7-port output surface. The equivalence Execution is
declared at `executions/orchidee-phenology-equivalence.json`.

## Files

```
source/                          # Fortran probe + 4 ORCHIDEE stubs (vendored
  probe_phenology.F90            # from contract-stress-test round-002,
  ioipsl_para_stub.F90           # unchanged)
  xios_orchidee_stub.F90
  stomate_data_stub.F90
  time_stub.F90
  build.sh                       # writes ../build/oracle_phenology
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_phenology               # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_phenology
oracle.json                      # atom declaration

__init__.py                      # empty (proper Python package)
```

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int) -> dict[str, Any]`. They are
pure modulo the oracle's subprocess call; re-invocation with the same
triple reproduces the same dict bit-for-bit (`numpy.random.default_rng`
PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.phenology.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.phenology.jax_op`  | 7 ndarrays, one per output port (6 INTENT(inout) + `begin_leaves`) |
| `orchidee.phenology.oracle`  | 7 ndarrays, one per output port |

`mode_index` toggles `last_ts_year_int` through the two `_MODES` rows:

| `mode_index` | `probe_id` | `last_ts_year_int` |
|:-:|:-:|:-:|
| 0 | `phenology.m0` | 0 |
| 1 | `phenology.m1` | 1 |

`last_ts_year_int` gates the source body's §4-preamble evergreen-recovery
block (`stomate_phenology.f90:435`): when 1, biomass/co2 receive the
LastTsYear inject for evergreen (`pheno_model == "none"` with
`always_init`) PFTs. The probe stages it per-case from the wire header
(`probe_phenology.F90:1326`).

Pinned shape axes: `nvm=13`, `nleafages=4`, `nparts=8`, `nelements=1`.
`dt` is held at `1.0 day` (a source-admissible default; not in the mode
binding).

`begin_leaves` is `LOGICAL` in the source; the probe emits it as
`MERGE(1._r_std, 0._r_std, ...)` so the marker section is float64. The JAX
op casts its `bool` output to `float64` 0./1. on the comparison surface so
the differential sees matched dtype.

## Building the oracle

```bash
cd atoms/orchidee/phenology/source
bash build.sh
```

Lands at `atoms/orchidee/phenology/build/oracle_phenology`. Object
files (`.o`) and module files (`.mod`) are written into the same `build/`
directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe uses only stubs for `ioipsl_para`
  (parallel I/O), `xios_orchidee` (XIOS output), `stomate_data` (history
  handles), and `time` (`LastTsYear`), all vendored.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored
at the repo root via `atoms/**/build/`. On a host without gfortran, the
oracle atom's `run()` raises `FileNotFoundError` with a hint to run
`build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.phenology.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=1)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.phenology.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=1)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_phenology)
from atoms.orchidee.phenology.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=1)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×4×2 = 32-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/phenology/sampler.json",
        "atoms/orchidee/phenology/jax_op.json",
        "atoms/orchidee/phenology/oracle.json",
    ))
}
executions = {
    "orchidee-phenology-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-phenology-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-phenology-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-phenology-equivalence-demo",
    executions=["orchidee-phenology-equivalence"],
    parameter_overrides={
        "orchidee-phenology-equivalence": {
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
    run, "orchidee-phenology-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/phenology/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/phenology/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/phenology/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above.
