# orchidee.pftinout

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE pftinout`
(`src_stomate/lpj_pftinout.f90:128-485` + lifecycle helper
`pftinout_clear` at `:67-69`, ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 16-port output surface. The equivalence Execution is
declared at `executions/orchidee-pftinout-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stub (vendored from
  probe_pftinout.F90             # contract-stress-test round-002, unchanged)
  ioipsl_para_stub.F90
  build.sh                       # writes ../build/oracle_pftinout
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_pftinout                # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_pftinout
oracle.json                      # atom declaration

__init__.py                      # empty (proper Python package)
```

Note: pftinout only requires the `ioipsl_para` stub (`xios_orchidee` is not
referenced — verified against the probe's `USE` list). This differs from
`establish`, which carries both stubs.

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int) -> dict[str, Any]`. They are pure
modulo the oracle's subprocess call; re-invocation with the same triple
reproduces the same dict bit-for-bit (`numpy.random.default_rng` PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.pftinout.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.pftinout.jax_op`  | 16 ndarrays, one per port |
| `orchidee.pftinout.oracle`  | 16 ndarrays, one per port |

`mode_index` selects which row of `_MODES` (in `sampler.py`) binds
`treat_expansion`. Only 2 modes — `firstcall` is pinned to 0 because the
lifecycle flag carries no numerical signal (the only `WRITE(numout,*)` it
gates is routed to a scratch unit):

| `mode_index` | `probe_id` | `treat_expansion` | `firstcall` |
|:-:|:-:|:-:|:-:|
| 0 | `pftinout.t0` | 0 | 0 |
| 1 | `pftinout.t1` | 1 | 0 |

Pinned shape axes: `nvm=13`, `NbNeighb=8`, `nleafages=4`, `nparts=8`,
`nelements=1`. The Fortran probe aborts via `ipslerr` if `NbNeighb /= 8`
(`:320-323`).

## Output port surface

The 16 INTENT(out)+INTENT(inout) ports the round-002 probe emits, in
stdout order (vendored as `OUTPUT_PORTS` in `jax_op.py`):

```
avail_tree, avail_grass, biomass, ind, age, leaf_frac,
npp_longterm, lm_lastyearmax, senescence, PFTpresent,
everywhere, when_growthinit, need_adjacent, RIP_time,
co2_to_bm, veget_cov_max
```

LOGICAL ports (`senescence`, `PFTpresent`, `need_adjacent`) are emitted as
float64 (1.0 / 0.0) on both sides — the probe via `MERGE(un, zero, v)`,
the JAX op via an explicit cast in the `run()` shim — so the differential
operates on a uniform float64 surface.

## Building the oracle

```bash
cd atoms/orchidee/pftinout/source
bash build.sh
```

Lands at `atoms/orchidee/pftinout/build/oracle_pftinout`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe uses only the `ioipsl_para` stub
  (vendored).

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.pftinout.sampler import run as sample
draw = sample(seed=0, npts=8, mode_index=1)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.pftinout.jax_op import run as jax_run
out = jax_run(seed=0, npts=8, mode_index=1)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_pftinout)
from atoms.orchidee.pftinout.oracle import run as oracle_run
out = oracle_run(seed=0, npts=8, mode_index=1)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×3×2 = 24-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/pftinout/sampler.json",
        "atoms/orchidee/pftinout/jax_op.json",
        "atoms/orchidee/pftinout/oracle.json",
    ))
}
executions = {
    "orchidee-pftinout-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-pftinout-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-pftinout-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-pftinout-equivalence-demo",
    executions=["orchidee-pftinout-equivalence"],
    parameter_overrides={
        "orchidee-pftinout-equivalence": {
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
    run, "orchidee-pftinout-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/pftinout/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/pftinout/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/pftinout/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above.
The original harness extracted `bm_sapl` from the round-002 probe; this
atomic packaging uses the source-faithful `_compute_bm_sapl()` fallback
in `jax_op.py` (line-mapped to `stomate_data.f90:252-312`) so the JAX op
is self-contained and the differential is a test of the `pftinout` body
arithmetic plus the sapling-init closure.
