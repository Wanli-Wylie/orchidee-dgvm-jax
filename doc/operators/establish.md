# orchidee.establish

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE establish`
(`src_stomate/lpj_establish.f90:100-801` at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 9-port output surface. The equivalence Execution is
declared at `executions/orchidee-establish-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stubs (vendored from
  probe_establish.F90            # contract-stress-test round-002, unchanged)
  ioipsl_para_stub.F90
  xios_orchidee_stub.F90
  build.sh                       # writes ../build/oracle_establish
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_establish               # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_binary_be.py         # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_establish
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
| `orchidee.establish.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.establish.jax_op`  | 9 ndarrays, one per INTENT(inout) port |
| `orchidee.establish.oracle`  | 9 ndarrays, one per INTENT(inout) port |

`mode_index` rotates the trio `(ok_dgvm, treat_expansion, ok_herbivores)`
through the four contract-stress-test `_MODES` rows:

| `mode_index` | `probe_id` | `ok_dgvm` | `treat_expansion` | `ok_herbivores` |
|:-:|:-:|:-:|:-:|:-:|
| 0 | `establish.p01` | 1 | 0 | 0 |
| 1 | `establish.p02` | 1 | 1 | 0 |
| 2 | `establish.p03` | 0 | 0 | 0 |
| 3 | `establish.p04` | 1 | 0 | 1 |

Pinned shape axes: `nvm=13`, `NbNeighb=8`, `nleafages=4`, `nparts=8`,
`nelements=1`. The Fortran probe aborts via `ipslerr` if `NbNeighb /= 8`.

## Building the oracle

```bash
cd atoms/orchidee/establish/source
bash build.sh
```

Lands at `atoms/orchidee/establish/build/oracle_establish`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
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
from atoms.orchidee.establish.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=2)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.establish.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=2)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_establish)
from atoms.orchidee.establish.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=2)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×4×4 = 64-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/establish/sampler.json",
        "atoms/orchidee/establish/jax_op.json",
        "atoms/orchidee/establish/oracle.json",
    ))
}
executions = {
    "orchidee-establish-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-establish-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-establish-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-establish-equivalence-demo",
    executions=["orchidee-establish-equivalence"],
    parameter_overrides={
        "orchidee-establish-equivalence": {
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
    run, "orchidee-establish-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/establish/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/establish/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/establish/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above.
