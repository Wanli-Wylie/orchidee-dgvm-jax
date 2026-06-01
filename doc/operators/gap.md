# orchidee.gap

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE gap` (the DGVM
gap-mortality step). The body-of-record was **extracted** from the K-cycle
round-005 DGVM-chain composition rather than from a contract-stress-test
round, because gap was never given a standalone scaffolding on `main`:

* **Fortran**: round-005 chain probe `probe_chain.F90:582-694` (113 LoC),
  which is itself a verbatim copy of the ORCHIDEE source-of-record
  `src_stomate/lpj_gap.f90:117-341`.
* **JAX**: round-005 chain composer `jax_composer.py:_gap_full_state` (lines
  901-1029), with chain-state plumbing replaced by a standalone
  `Inputs`/`Outputs` pair.

This directory packages three atoms — sampler, JAX op, Fortran oracle —
that share a deterministic input draw and emit a common 4-port output
surface. The equivalence Execution is declared at
`executions/orchidee-gap-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stubs
  probe_gap.F90                  # SUBROUTINE gap extracted from round-005 chain,
                                 # wrapped in a Variant-3 ascii_only_stdin driver
  ioipsl_para_stub.F90           # histwrite_p + ipslerr_p no-ops
  xios_orchidee_stub.F90         # xios_orchidee_send_field no-op
  build.sh                       # writes ../build/oracle_gap
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_gap                     # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_gap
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
| `orchidee.gap.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.gap.jax_op`  | 4 ndarrays, one per output port |
| `orchidee.gap.oracle`  | 4 ndarrays, one per output port |

`mode_index` rotates the pair `(ok_dgvm, lpj_gap_const_mort)` through four
`_MODES` rows, mirroring the kill atom's witness pattern:

| `mode_index` | `probe_id` | `ok_dgvm` | `lpj_gap_const_mort` | semantic                                       |
|:-:|:-:|:-:|:-:|:-:|
| 0 | `gap.p01` | 1 | 0 | DGVM, growth-efficiency mortality (default DGVM) |
| 1 | `gap.p02` | 1 | 1 | DGVM, constant residence-time mortality          |
| 2 | `gap.p03` | 0 | 0 | non-DGVM, growth-efficiency (grass branch fires) |
| 3 | `gap.p04` | 0 | 1 | non-DGVM, constant mortality (grass branch off)  |

Mode rationale:
* `ok_dgvm` toggles tree-branch DGVM-only sub-blocks (npp-kill, cold-mort,
  spring-frost, ind decay) AND gates whether the grass branch ever fires
  (the grass branch is guarded by `.NOT. ok_dgvm .AND. .NOT. lpj_gap_const_mort`).
* `lpj_gap_const_mort` toggles tree-branch mortality formula
  (growth-efficiency vs `dt / (residence_time*one_year)`).

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`. There are no probe-side
`ipslerr`/`ERROR STOP` assertions on axis shapes (the chain probe doesn't
re-check `NbNeighb` for the gap op).

## Port surface

### Inputs (probe READ order)
| pos | port               | shape                          | dtype | INTENT |
|:-:|---|---|---|---|
| —  | `dt`               | scalar                         | f64   | (header)  |
| 1  | `npp_longterm`     | `(npts, nvm)`                  | f64   | in        |
| 2  | `turnover_longterm`| `(npts, nvm, nparts, nelements)`| f64  | in        |
| 3  | `lm_lastyearmax`   | `(npts, nvm)`                  | f64   | in        |
| 4  | `PFTpresent`       | `(npts, nvm)`                  | bool  | in        |
| 5  | `t2m_min_daily`    | `(npts,)`                      | f64   | in        |
| 6  | `Tmin_spring_time` | `(npts, nvm)`                  | f64   | in        |
| 7  | `biomass`          | `(npts, nvm, nparts, nelements)`| f64  | inout     |
| 8  | `ind`              | `(npts, nvm)`                  | f64   | inout     |
| 9  | `bm_to_litter`     | `(npts, nvm, nparts, nelements)`| f64  | inout     |

### Outputs (probe stdout order, `jax_op.OUTPUT_PORTS`)
| port           | shape                            | INTENT  |
|---|---|---|
| `mortality`    | `(npts, nvm)`                    | out     |
| `biomass`      | `(npts, nvm, nparts, nelements)` | inout   |
| `ind`          | `(npts, nvm)`                    | inout   |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | inout   |

### Intentionally-absent ports
None of the SUBROUTINE arglist ports are body-inactive — all 6 INTENT(in)
ports are read by the body. The non-port closure values
(`ok_dgvm`, `lpj_gap_const_mort`, the PFT tables `is_tree`, `sla`,
`residence_time`, `tmin_crit`, `availability_fact`, `leaf_tab`, `pheno_type`,
the constants `one_year`, `min_stomate`, etc.) are baked into the Fortran
probe's `probe_gap_closure` module and into the JAX op's `Closures` class.

## Building the oracle

```bash
cd atoms/orchidee/gap/source
bash build.sh
```

Lands at `atoms/orchidee/gap/build/oracle_gap`. Object files (`.o`) and module
files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the round-005 chain probe was built with Homebrew GCC
  15.2.0_1 (gfortran 15.2.0) on macOS arm64. gfortran 9+ on Linux should
  work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe uses only stubs for `ioipsl_para`
  (`histwrite_p` + `ipslerr_p`) and `xios_orchidee`
  (`xios_orchidee_send_field`), both vendored from the round-005 shared stubs.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.gap.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=2)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.gap.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=2)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_gap)
from atoms.orchidee.gap.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=2)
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
        "atoms/orchidee/gap/sampler.json",
        "atoms/orchidee/gap/jax_op.json",
        "atoms/orchidee/gap/oracle.json",
    ))
}
executions = {
    "orchidee-gap-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-gap-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-gap-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-gap-equivalence-demo",
    executions=["orchidee-gap-equivalence"],
    parameter_overrides={
        "orchidee-gap-equivalence": {
            "seed": [0], "npts": [1], "mode_index": [0],
        }
    },
)
execute_run(run, atoms=atoms, executions=executions)
```

## Analysis pattern

Comparison and tolerance live in caller code, not in the atom or schema. For
gap, the chain-criterion tolerance is `atol=1e-10, rtol=1e-8` (a touch looser
than the contract-stress-test atoms' `1e-12` because mortality is a product
of several arithmetic steps and biomass/bm_to_litter mutate over more
floating-point operations):

```python
from framework.schemas import Run
from framework.analysis import (
    pair_artifacts, load_artifact, per_field_diff, apply_tolerance,
)

run = Run.model_validate_json((ROOT / "runs/.../run.json").read_text())
for point, jax_paths, oracle_paths in pair_artifacts(
    run, "orchidee-gap-equivalence", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    passed = apply_tolerance(diffs, atol=1e-10, rtol=1e-8)
    print(point, "PASS" if passed else "FAIL", diffs)
```

## Provenance

Vendored from `main` branch (commit at task dispatch):

* **Fortran source**:
  `resources/explorations/v1-archived/K-operator-composition/rounds/round-005/outputs/composition/probe_chain.F90:582-694`
  (the gap SUBROUTINE) plus the dimensional / PFT / mode-flag closure from
  `probe_chain.F90:39-243` (only the subset gap reads is carried over) and
  the `xios_orchidee` / `ioipsl_para` stubs from the same workspace's
  `shared_stubs.F90`.
* **JAX op**:
  `resources/explorations/v1-archived/K-operator-composition/rounds/round-005/outputs/composition/jax_composer.py`
  `_gap_full_state` at lines 901-1029, plus `_safe_div` at line 310, plus
  the dimensional / PFT-table constants from the `Closures`-equivalent
  section at lines 164-275.

The standalone wire format and sampler are authored fresh for this atomic
shape (no pre-existing standalone scaffolding for gap on `main`).
