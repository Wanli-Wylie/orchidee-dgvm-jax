# orchidee.kill

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE kill`
(`src_stomate/lpj_kill.f90:63-262` at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). This directory packages three
atoms — sampler, JAX op, Fortran oracle — that share a deterministic input
draw and emit a common 14-port output surface. The equivalence Execution is
declared at `executions/orchidee-kill-equivalence.json`.

## Files

```
source/                          # Fortran probe (vendored from contract-stress-
  probe_kill.F90                 # test round-002, unchanged). NO stubs: the
  build.sh                       # kill body has no severable external call;
                                 # the *_stub.F90 glob is a no-op under
                                 # nullglob. build.sh writes ../build/oracle_kill
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_kill                    # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor.py                   # ascii_only_stdin wire encoder (used by
                                 # oracle.py only). Vendored as-is from main;
                                 # `from sampler import` rewritten to
                                 # `from .sampler import`. Not exposed as an
                                 # atom.

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_kill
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
| `orchidee.kill.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.kill.jax_op`  | 14 ndarrays, one per INTENT(inout) port |
| `orchidee.kill.oracle`  | 14 ndarrays, one per INTENT(inout) port |

`mode_index` rotates the pair `(ok_dgvm, lpj_gap_const_mort)` through the four
contract-stress-test `_MODES` rows:

| `mode_index` | `probe_id` | `ok_dgvm` | `lpj_gap_const_mort` | branch exercised |
|:-:|:-:|:-:|:-:|:--|
| 0 | `kill.p01` | 1 | 0 | DGVM kill (no const-mort) |
| 1 | `kill.p02` | 1 | 1 | DGVM kill (const-mort) |
| 2 | `kill.p03` | 0 | 0 | static kill + grass NPP overwrite |
| 3 | `kill.p04` | 0 | 1 | static kill (const-mort suppresses NPP overwrite) |

Pinned shape axes: `nvm=13`, `nleafages=4`, `nparts=8`, `nelements=1`. `npts`
is runtime-generic. The sampler structures kill-predicate triggers on
~30% of cells per natural-PFT slot so each draw exercises the active kill
branch non-trivially (see `_seed_dgvm_kill_triggers` /
`_seed_static_kill_triggers`).

### Intentionally-absent ports

* `lai`           — body-inactive INTENT(in) (only textual occurrence in the
                    body is the commented-out line at `lpj_kill.f90:230`).
                    Dropped from sampler / distributor / JAX / probe surfaces.
* `whichroutine`  — diagnostic-only INTENT(in) (read once inside a
                    `printlev>=2` WRITE; probe pins `printlev=0`). The probe
                    supplies its own fixed CHARACTER token internally; not on
                    the wire.

### Output surface (14 INTENT(inout) ports, probe stdout order)

```
senescence  PFTpresent  cn_ind  ind  RIP_time  age  when_growthinit
everywhere  veget_cov_max  npp_longterm  leaf_age  leaf_frac
biomass  bm_to_litter
```

Logical ports (`senescence`, `PFTpresent`) are returned as `bool` ndarrays by
both atoms; the oracle parses them from integer 0/1 tokens and converts.

The probe additionally emits a trailing `# conservation_residual` scalar per
case (the optional non-gating physical-semantic oracle: `|sum(biomass +
bm_to_litter)_post - _pre| / |..._pre|`); this oracle wrapper reads and
discards it (not on the OutputSpec surface).

## Building the oracle

```bash
cd atoms/orchidee/kill/source
bash build.sh
```

Lands at `atoms/orchidee/kill/build/oracle_kill`. Object files (`.o`)
and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — the original probe was pinned to Homebrew GCC 15.2.0_1
  (gfortran 15.2.0). Other versions may work; the flags are
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* No external libraries — `probe_kill.F90` is a single compilation unit
  (closure module + lpj_kill module + io module + PROGRAM driver) and the
  kill body issues no SUBROUTINE/FUNCTION call to any external module.

### Platform note

The oracle binary is built per-host; the `build/` directory is gitignored at
the repo root via `atoms/**/build/`. On a host without gfortran, the oracle
atom's `run()` raises `FileNotFoundError` with a hint to run `build.sh`.

## Probe assertions (host-side equivalence-relevant invariants)

* `npts > 0` (probe aborts via `ERROR STOP 'probe_kill: nonpositive npts'`).
* `n_cases` integer is the first stdin token (any I/O short-read aborts via
  `ERROR STOP 'probe_kill: short stdin'`).
* `printlev = 0` is pinned in the lowered closure, so the `printlev>=2`
  diagnostic WRITE at `lpj_kill.f90:247-254` never fires and stdout stays
  marker-clean.

## Invoking each atom standalone

```python
# sampler — just draw the inputs
from atoms.orchidee.kill.sampler import run as sample
draw = sample(seed=0, npts=8, mode_index=2)
print(sorted(draw["draw"].keys()))

# JAX op — runs the JIT-compiled JAX rewrite
from atoms.orchidee.kill.jax_op import run as jax_run
out = jax_run(seed=0, npts=8, mode_index=2)
print({k: v.shape for k, v in out.items()})

# Oracle — runs the Fortran subprocess (requires build/oracle_kill)
from atoms.orchidee.kill.oracle import run as oracle_run
out = oracle_run(seed=0, npts=8, mode_index=2)
print({k: v.shape for k, v in out.items()})
```

## Running the equivalence Execution

The framework runner schedules both Steps over the 4×3×4 = 48-point grid.
Comparison and tolerance live in caller code, not in the atom or schema:

```python
from framework.schemas import Run
from framework.analysis import (
    pair_artifacts, load_artifact, per_field_diff, apply_tolerance,
)

run = Run.model_validate_json((ROOT / "runs/.../run.json").read_text())
for point, jax_paths, oracle_paths in pair_artifacts(
    run, "orchidee-kill-equivalence", "jax", "oracle"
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

* Fortran source: `resources/explorations/contract-stress-test/probing-fortran/rounds/round-002/outputs/kill/`
* Sampler + distributor: `resources/explorations/contract-stress-test/exploring-distributions/rounds/round-001/outputs/kill/`
* JAX op: `resources/explorations/contract-stress-test/writing-jax/rounds/round-001/outputs/kill/jax_op.py`

The original `alignment_run.py` is intentionally not vendored — the
equivalence loop is reconstructed from the framework primitives above. Only
the `OUTPUT_PORTS` constant and per-port rank table were lifted (into
`jax_op.py`) so the port list lives next to the op rather than in a harness.
