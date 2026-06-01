# orchidee.fire

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE fire`
(`src_stomate/lpj_fire.f90:120-519` at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 9-port output surface (1 INTENT(out) +
8 INTENT(inout)). The equivalence Execution is declared at
`executions/orchidee-fire-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stubs (vendored from
  probe_fire.F90                 # contract-stress-test round-002, unchanged)
  defprec_stub.F90               # kind parameters (i_std, r_std)
  ioipsl_para_stub.F90           # histwrite_p no-op
  xios_orchidee_stub.F90         # xios_orchidee_send_field no-op
  build.sh                       # writes ../build/oracle_fire
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_fire                    # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_argv_binary.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_fire
oracle.json                      # atom declaration

__init__.py                      # empty (proper Python package)
```

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int) -> dict[str, Any]`. They are
pure modulo the oracle's subprocess call; re-invocation with the same triple
reproduces the same dict bit-for-bit (`numpy.random.default_rng` PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.fire.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.fire.jax_op`  | 9 ndarrays — `co2_fire` plus the 8 INTENT(inout) ports |
| `orchidee.fire.oracle`  | 9 ndarrays — same port surface, computed by the Fortran oracle |

`mode_index` selects the row directly out of the four mode arms:

| `mode_index` | `probe_id`      | `disable_fire` | `spinup_analytic` | `ok_dgvm` | `lpj_gap_const_mort` | semantic |
|:-:|:-:|:-:|:-:|:-:|:-:|:--|
| 0 | `O.fire.r1.p01` | 0 | 0 | 1 | 0 | DGVM dynamic + real fire-fraction / firedeath branches |
| 1 | `O.fire.r1.p02` | 1 | 0 | 1 | 0 | `disable_fire` ON — source default per constantes_var.f90:341 |
| 2 | `O.fire.r1.p03` | 0 | 1 | 1 | 0 | `spinup_analytic` ON — the MatrixA analytic-spinup branch (:476-490) |
| 3 | `O.fire.r1.p04` | 0 | 0 | 0 | 1 | `ok_dgvm` OFF + `gap_const_mort` ON — no dynamic tree-density gate |

Pinned shape axes: `nvm=13`, `nlitt=2`, `nlevs=2`, `nparts=8`,
`nelements=1`, `nbpools=7`. The Fortran probe `ERROR STOP 3`s if
`nvm /= 13` (probe_fire.F90:906-909); the others are compile-time
PARAMETERs the probe carries.

`fire` is a per-cell tendency operator with no cross-cell coupling. The
operator-specific physical-semantic axes `nlitt` (litter pools: metabolic,
structural) and `nlevs` (litter levels: above, below) flow through the
`litter` port and supporting indices.

## INTENT(in) ports intentionally absent from the wire

`veget_cov_max` (INTENT(in), `lpj_fire.f90:146`) appears in the formal
argument list but is read by no body expression — it is body-inactive and
dropped from both the sampler emission and the round-002 probe's wire.

## Probe-side hard assertions

* argc < 1 → `ERROR STOP 1` (missing payload-file argv).
* `OPEN(payload_path)` failure → `ERROR STOP 2`.
* `nvm /= 13` → `ERROR STOP 3`.
* Short payload (any of the 12 READ statements EOFs) → `ERROR STOP 4`.

## Building the oracle

```bash
cd atoms/orchidee/fire/source
bash build.sh
```

Lands at `atoms/orchidee/fire/build/oracle_fire`. Object files (`.o`)
and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe uses only stubs for `defprec` (kind
  parameters), `ioipsl_para` (parallel I/O), and `xios_orchidee` (XIOS
  output), all vendored.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored
at the repo root via `atoms/**/build/`. On a host without gfortran, the
oracle atom's `run()` raises `FileNotFoundError` with a hint to run
`build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.fire.sampler import run as sample
draw = sample(seed=0, npts=8, mode_index=2)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.fire.jax_op import run as jax_run
out = jax_run(seed=0, npts=8, mode_index=2)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_fire)
from atoms.orchidee.fire.oracle import run as oracle_run
out = oracle_run(seed=0, npts=8, mode_index=2)
print({k: v.shape for k, v in out.items()})
```

## Wire format

The Fortran probe consumes Variant 2 (`argv_binary_ascii_header`): an ASCII
header on stdin plus a binary Float64 STREAM payload in a tempfile passed
on argv[1]. Standard Fortran cannot mix formatted and unformatted reads on
one unit, so the channels split:

* **stdin (ASCII)** — `n_cases`, then per case `probe_id` /
  `npts disable_fire spinup_analytic ok_dgvm lpj_gap_const_mort` / `dt`.
* **argv[1] (binary)** — 12 payload ports in declared READ order
  (`litterpart, litterhum_daily, t2m_daily, lignin_struc, fireindex,
  firelitter, biomass, ind, litter, dead_leaves, bm_to_litter, MatrixA`),
  each Fortran-column-major-flattened, host byte order.

The vendored `distributor_argv_binary.py` produces both halves; the
oracle atom writes the binary half to a fresh tempfile, runs the probe,
and unlinks the tempfile.

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×3×4 = 48-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/fire/sampler.json",
        "atoms/orchidee/fire/jax_op.json",
        "atoms/orchidee/fire/oracle.json",
    ))
}
executions = {
    "orchidee-fire-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-fire-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-fire-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-fire-equivalence-demo",
    executions=["orchidee-fire-equivalence"],
    parameter_overrides={
        "orchidee-fire-equivalence": {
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
    run, "orchidee-fire-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/fire/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/fire/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/fire/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above. The
`OUTPUT_PORTS` constant and the four-arm mode mapping are the only items
lifted from it.
