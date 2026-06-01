# orchidee.prescribe

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE prescribe`
(`src_stomate/stomate_prescribe.f90:90-346`, plus the `prescribe_clear`
lifecycle helper at `:52-54`, at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 8-port output surface. The equivalence Execution is
declared at `executions/orchidee-prescribe-equivalence.json`.

## Files

```
source/                          # Fortran probe (vendored from contract-stress-
  probe_prescribe.F90            # test round-002, unchanged). prescribe is a
                                 # zero-stub workspace — the probe inlines its
                                 # lowered closure modules (defprec, ioipsl_para,
                                 # stomate_data, constantes, pft_parameters).
  build.sh                       # writes ../build/oracle_prescribe
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_prescribe               # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_prescribe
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
| `orchidee.prescribe.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.prescribe.jax_op`  | 8 ndarrays, one per INTENT(inout) port |
| `orchidee.prescribe.oracle`  | 8 ndarrays, one per INTENT(inout) port |

`mode_index` rotates the trio `(ok_dgvm, lpj_gap_const_mort, restart_none)`
through the four contract-stress-test `_MODES` arms:

| `mode_index` | arm_name | `ok_dgvm` | `lpj_gap_const_mort` | `restart_none` |
|:-:|:-:|:-:|:-:|:-:|
| 0 | `arm_static_init`       | 0 | 1 | 1 |
| 1 | `arm_static_norestart`  | 0 | 1 | 0 |
| 2 | `arm_dgvm_init`         | 1 | 1 | 1 |
| 3 | `arm_dgvm_norestart`    | 1 | 0 | 0 |

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`, `nleafages=4`. The
per-PFT closure tables (`natural`, `is_tree`, `pheno_code`, `maxdia`,
`bm_sapl`) are registry-staged on the Variant-3 wire — they ride the draw as
`closure` metadata rather than INTENT ports.

## Building the oracle

```bash
cd atoms/orchidee/prescribe/source
bash build.sh
```

Lands at `atoms/orchidee/prescribe/build/oracle_prescribe`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — prescribe is a zero-stub workspace; the lowered
  closure modules (defprec, ioipsl_para, stomate_data, constantes,
  pft_parameters) are inlined inside `probe_prescribe.F90`.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.prescribe.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=2)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.prescribe.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=2)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_prescribe)
from atoms.orchidee.prescribe.oracle import run as oracle_run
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
        "atoms/orchidee/prescribe/sampler.json",
        "atoms/orchidee/prescribe/jax_op.json",
        "atoms/orchidee/prescribe/oracle.json",
    ))
}
executions = {
    "orchidee-prescribe-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-prescribe-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-prescribe-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-prescribe-equivalence-demo",
    executions=["orchidee-prescribe-equivalence"],
    parameter_overrides={
        "orchidee-prescribe-equivalence": {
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
    run, "orchidee-prescribe-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/prescribe/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/prescribe/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/prescribe/jax_op.py`
* `OUTPUT_PORTS` constant: lifted from the original `writing-jax/.../prescribe/alignment_run.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above.
