# orchidee.stomate_lcchange

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE lcchange_main`
(`src_stomate/stomate_lcchange.f90:76-376` at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 26-port output surface. The equivalence Execution is
declared at `executions/orchidee-stomate_lcchange-equivalence.json`.

## Files

```
source/                          # Fortran probe + ORCHIDEE stubs (vendored from
  probe_stomate_lcchange.F90     # contract-stress-test round-002, unchanged)
  ioipsl_para_stub.F90           # (compiled but unreferenced — see "Stubs" below)
  xios_orchidee_stub.F90         # (compiled but unreferenced — see "Stubs" below)
  build.sh                       # writes ../build/oracle_stomate_lcchange
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_stomate_lcchange        # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_stomate_lcchange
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
| `orchidee.stomate_lcchange.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface (23 wire ports + header scalars) |
| `orchidee.stomate_lcchange.jax_op`  | 26 ndarrays, one per output port (6 INTENT(out) + 20 INTENT(inout)) |
| `orchidee.stomate_lcchange.oracle`  | 26 ndarrays, one per output port |

`PFTpresent` and `senescence` are emitted as bool ndarrays (their declared
LOGICAL dtype); the remaining 24 output ports are float64.

## No mode sweep

**This atom is the only `orchidee.*` operator with no mode sweep.** The
source `lcchange_main` carries no discrete mode flag (probing-fortran round-002
response.md §8 note 1); the operator branches only on continuous input data:

* `delta_veg(j) > min_stomate`     → increase branch (`:214`)
* `delta_veg(j) < -min_stomate`    → decrease branch (`:202`)
* `veget_cov_max_old(i,j) < min_stomate` → new-establishment sub-branch (`:217`)
* `veget_cov_max_new(i,j) < min_stomate` → total-reduction sub-branch (`:311`)

The atom callable still accepts `mode_index` as a third parameter for uniformity
with the other seven `orchidee.*` atoms. Internally, `mode_index` is
threaded into `_draw_one` as the `draw_index` argument that rotates the per-cell
forced-band slot selection in `_make_veget_pair`. The canonical Execution holds
`mode_index: [0]` — a single rotation. Other values of `mode_index` produce
deterministically different draws but do not select a structurally different
sub-computation.

The Execution parameter grid is therefore 4 × 4 × 1 = 16 grid points (vs the
4 × 4 × 4 = 64 of the mode-swept siblings).

## Output-port surface (26 ports)

| Kind | Ports |
|------|-------|
| INTENT(out) | `convflux`, `cflux_prod10`, `cflux_prod100`, `convfluxpft`, `fDeforestToProduct`, `fLulccResidue` |
| INTENT(inout) (real) | `biomass`, `ind`, `age`, `when_growthinit`, `everywhere`, `co2_to_bm`, `bm_to_litter`, `turnover_daily`, `cn_ind`, `flux10`, `flux100`, `prod10`, `prod100`, `leaf_frac`, `npp_longterm`, `lm_lastyearmax`, `litter`, `carbon` |
| INTENT(inout) (LOGICAL → bool) | `PFTpresent`, `senescence` |

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`, `nleafages=4`,
`nlitt=2`, `nlevs=2`, `ncarb=3`. Product-pool age axes are source body literals
(`flux10` `(npts,10)`, `flux100` `(npts,100)`, `prod10` `(npts,0:10) → (npts,11)`,
`prod100` `(npts,0:100) → (npts,101)`).

## Building the oracle

```bash
cd atoms/orchidee/stomate_lcchange/source
bash build.sh
```

Lands at `atoms/orchidee/stomate_lcchange/build/oracle_stomate_lcchange`.
Object files (`.o`) and module files (`.mod`) are written into the same
`build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — the probe is Pattern A (closure baked inline) and
  issues no CALL statements.

### Stubs

The probing-fortran round-002 workspace for `stomate_lcchange` ships ZERO
stubs (the probe's body issues no `CALL` and `USE`s only its own internal
`lcchange_closure` / `lcchange_probe` modules). For parity with the other
`orchidee.*` atoms, the `ioipsl_para_stub.F90` and `xios_orchidee_stub.F90`
files are vendored from the `establish` atom. They are compiled and their
object files are linked into the binary, but their symbols are never
referenced. They are harmless padding.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.stomate_lcchange.sampler import run as sample
draw = sample(seed=0, npts=4, mode_index=0)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.stomate_lcchange.jax_op import run as jax_run
out = jax_run(seed=0, npts=4, mode_index=0)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_stomate_lcchange)
from atoms.orchidee.stomate_lcchange.oracle import run as oracle_run
out = oracle_run(seed=0, npts=4, mode_index=0)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×4×1 = 16-point grid:

```python
import json
from pathlib import Path
from framework.schemas import Atom, Execution, Run
from framework.runner import execute_run

ROOT = Path("/path/to/anyearth-experiments")
atoms = {
    a["name"]: Atom.model_validate(a)
    for a in (json.loads((ROOT / p).read_text()) for p in (
        "atoms/orchidee/stomate_lcchange/sampler.json",
        "atoms/orchidee/stomate_lcchange/jax_op.json",
        "atoms/orchidee/stomate_lcchange/oracle.json",
    ))
}
executions = {
    "orchidee-stomate_lcchange-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-stomate_lcchange-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-stomate_lcchange-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-stomate_lcchange-equivalence-demo",
    executions=["orchidee-stomate_lcchange-equivalence"],
    parameter_overrides={
        "orchidee-stomate_lcchange-equivalence": {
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
    run, "orchidee-stomate_lcchange-equivalence", "jax", "oracle"
):
    a = {k: load_artifact(run.run_dir, p, "npz") for k, p in jax_paths.items()}
    b = {k: load_artifact(run.run_dir, p, "npz") for k, p in oracle_paths.items()}
    diffs = per_field_diff(a, b)
    passed = apply_tolerance(diffs, atol=1e-12, rtol=1e-12)
    print(point, "PASS" if passed else "FAIL", diffs)
```

The `(atol=1e-12, rtol=1e-12)` settings match the contract-stress-test
round-001 verification configuration; the framework does not impose them.
Note that `per_field_diff` casts to float and skips non-numeric fields — for
the two bool ports (`PFTpresent`, `senescence`), `False → 0.0` and `True →
1.0` so a mismatch surfaces as `max_abs = 1.0` and the tolerance test fails
under any non-trivial atol/rtol; caller code may want a dedicated bool-equal
predicate for those two ports.

## Provenance

Vendored from `main` branch (commit at task dispatch):

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/stomate_lcchange/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/stomate_lcchange/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/stomate_lcchange/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above. The
`OUTPUT_PORTS` constant (26 ports in the round-002 probe's stdout-emission
order) is lifted into `jax_op.py` so the port list lives next to the op.
