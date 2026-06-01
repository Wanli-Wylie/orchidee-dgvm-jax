# orchidee.light

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE light`
(`src_stomate/lpj_light.f90:198-572`, at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages
three atoms — sampler, JAX op, Fortran oracle — that share a
deterministic input draw and emit a common 5-port output surface. The
equivalence Execution is declared at
`executions/orchidee-light-equivalence.json`.

Unlike the sibling `prescribe` / `season` / `establish` workspaces,
`light` had no pre-extracted standalone scaffolding on `main`. The
Fortran SUBROUTINE body is extracted verbatim from the K round-005
monolithic chain probe (`probe_chain.F90:700-899`), and the JAX
candidate is vendored from the K round-005 `_light_dgvm` leaf function
(jax_composer.py:1054-1184). The non-DGVM branch
(`ok_dgvm=.FALSE.`; lpj_light.f90:340-373) is authored fresh in
`jax_op.py` — the K round-005 composer never witnessed that arm and
its `_light_full_state` placeholder raised `NotImplementedError`.

## Files

```
source/                            # Fortran probe
  probe_light.F90                  # closure-lowering modules +
                                   # SUBROUTINE light (verbatim) +
                                   # PROGRAM driver (ASCII-stdin Variant-3)
  ioipsl_para_stub.F90             # histwrite_p no-op stub
  xios_orchidee_stub.F90           # xios_orchidee_send_field no-op stub
  build.sh                         # writes ../build/oracle_light
build/                             # gitignored (atoms/**/build/); host-specific
  oracle_light                     # produced by build.sh

sampler.py                         # deterministic seeded input draw
sampler.json                       # atom declaration

distributor_ascii_stdin.py         # wire encoder (used by oracle.py only)

jax_op.py                          # JAX rewrite + framework run() shim
jax_op.json                        # atom declaration

oracle.py                          # subprocess wrapper around oracle_light
oracle.json                        # atom declaration

__init__.py                        # empty (proper Python package)
```

## Atom callables

All three atoms share the signature
`run(seed: int, npts: int, mode_index: int) -> dict[str, Any]`. They are
pure modulo the oracle's subprocess call; re-invocation with the same
triple reproduces the same dict bit-for-bit
(`numpy.random.default_rng` PCG64).

| Atom | Returns |
|------|---------|
| `orchidee.light.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.light.jax_op`  | 5 ndarrays, one per INTENT(inout) port |
| `orchidee.light.oracle`  | 5 ndarrays, one per INTENT(inout) port |

## Mode binding

`light` has exactly one mode-relevant flag — `ok_dgvm` — with a true
two-arm dispatch (Fortran `IF (ok_dgvm) ... ELSE ... ENDIF` at
lpj_light.f90:340). `mode_index` rotates through both arms:

| `mode_index` | `probe_id`     | `ok_dgvm` |
|:-:|:-:|:-:|
| 0 | `light.dgvm`   | 1 |
| 1 | `light.static` | 0 |

## Port surface

### Inputs

- INTENT(in) scalar: `dt` (time step, days).
- INTENT(in) arrays (probe READ order): `veget_cov_max(npts, nvm)`,
  `fpc_max(npts, nvm)`, `PFTpresent(npts, nvm)` LOGICAL,
  `cn_ind(npts, nvm)`, `lai(npts, nvm)`,
  `maxfpc_lastyear(npts, nvm)`, `lm_lastyearmax(npts, nvm)`.
- INTENT(inout) arrays: `ind(npts, nvm)`,
  `biomass(npts, nvm, nparts, nelements)`,
  `veget_lastlight(npts, nvm)`,
  `bm_to_litter(npts, nvm, nparts, nelements)`,
  `mortality(npts, nvm)`.

### Outputs (the 5 INTENT(inout) ports)

```python
OUTPUT_PORTS = (
    "ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality",
)
```

`mortality` is declared INTENT(inout) in the source SUBROUTINE but the
body never writes to it; the equivalence loop verifies the no-op
invariance.

## Pinned shape axes

`nvm=13`, `nparts=8`, `nelements=1`. The per-PFT closure tables
(`natural`, `is_tree`, `sla`, `ext_coeff`) are registry-staged on the
Variant-3 wire — they ride the draw as `closure` metadata rather than
INTENT ports.

## Probe assertions

The probe contains no `ERROR STOP` assertions in the body; the SUBROUTINE
body runs unconditionally for any well-formed input. The PROGRAM driver
emits `ERROR STOP` only on stdin read failures (malformed wire).

## Building the oracle

```bash
cd atoms/orchidee/light/source
bash build.sh
```

Lands at `atoms/orchidee/light/build/oracle_light`. Object files (`.o`)
and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probes were pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — `light` reaches only the
  `xios_orchidee_send_field` / `histwrite_p` external symbols, both
  severed by the no-op stub files in `source/`.

### Platform note

The oracle binary is built per-host; the `build/` directory is
gitignored at the repo root via `atoms/**/build/`. On a host without
gfortran, the oracle atom's `run()` raises `FileNotFoundError` with a
hint to run `build.sh`.

## Invoking each atom standalone

```python
from atoms.orchidee.light.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=0)
print(sorted(draw["draw"].keys()))

from atoms.orchidee.light.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=0)
print({k: v.shape for k, v in out.items()})

from atoms.orchidee.light.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=0)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/light/sampler.json",
        "atoms/orchidee/light/jax_op.json",
        "atoms/orchidee/light/oracle.json",
    ))
}
executions = {
    "orchidee-light-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-light-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-light-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-light-equivalence-demo",
    executions=["orchidee-light-equivalence"],
    parameter_overrides={
        "orchidee-light-equivalence": {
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
    run, "orchidee-light-equivalence", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    passed = apply_tolerance(diffs, atol=1e-10, rtol=1e-7)
    print(point, "PASS" if passed else "FAIL", diffs)
```

The chain-criterion tolerance `(atol=1e-10, rtol=1e-7)` is looser than
the atomic-default `1e-12` because `light` accumulates dense-canopy
arithmetic over float64 `fpc_nat`/`sumfpc_*` reductions; the
expression-by-expression order between the Fortran scalar loop and the
vectorized JAX rewrite differs.

## Provenance

* Fortran source: extracted from
  `resources/explorations/v1-archived/K-operator-composition/rounds/round-005/outputs/composition/probe_chain.F90:700-899`
  (the K round-005 monolithic chain probe, which carries the body
  verbatim from `src_stomate/lpj_light.f90:198-572`).
* JAX op DGVM branch: vendored from
  `.../round-005/outputs/composition/jax_composer.py:1054-1184`
  (`_light_dgvm`).
* JAX op non-DGVM branch: authored fresh from
  `src_stomate/lpj_light.f90:340-373`.
* Sampler + distributor: authored fresh (no pre-extracted standalone
  scaffolding on `main`); shape modeled on sibling
  `atoms/orchidee/prescribe/` (ascii-stdin wire, ConfigDict-style port
  metadata, registry-staged PFT closure tables).
