# orchidee.cover

Atomic equivalence harness for ORCHIDEE STOMATE `SUBROUTINE cover` — the
DGVM carbon-conservation dilution-rescale that rebalances biomass, litter,
soil-carbon, and respiration pools when vegetation coverage changes.

## Status

**Walking skeleton.** Built and verified on macOS arm64 (gfortran 15.2.0).
Sources extracted in this round; no prior atomic standalone existed on
`main` (the operator was carried only inside the round-005 chain probe).

## Source-of-record

* `SUBROUTINE cover` extracted verbatim from
  `resources/explorations/v1-archived/K-operator-composition/rounds/round-005/
  outputs/composition/probe_chain.F90:1372-1561`, which itself reproduces
  `src_stomate/lpj_cover.f90` from the ORCHIDEE monorepo at commit
  `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.
* JAX body vendored from `jax_composer.py:_cover_full_state` (same path),
  with the chain-state pytree reads inlined into a standalone `Inputs`
  dataclass mirroring the F90 dummy-arglist.

## Files

```
source/                          # Fortran probe
  probe_cover.F90                # SUBROUTINE cover body verbatim + PROGRAM
                                 # driver; in-file lowered closure (kind,
                                 # shape, index, scalar constants, natural()).
  ioipsl_para_stub.F90           # histwrite_p (no-op) + ipslerr_p (abort-on-3)
  build.sh                       # writes ../build/oracle_cover
build/                           # gitignored (atoms/**/build/); host-specific
  oracle_cover                   # produced by build.sh

sampler.py                       # deterministic seeded input draw
sampler.json                     # atom declaration

distributor_ascii_stdin.py       # wire encoder (used by oracle.py only)

jax_op.py                        # JAX rewrite + framework run() shim
jax_op.json                      # atom declaration

oracle.py                        # subprocess wrapper around oracle_cover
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
| `orchidee.cover.sampler` | `{"draw": <dict-of-ndarrays>}` — one populated input port surface |
| `orchidee.cover.jax_op`  | 15 ndarrays, one per INTENT(inout) port |
| `orchidee.cover.oracle`  | 15 ndarrays, one per INTENT(inout) port |

## Mode table

Cover has a single body-gating flag, `ok_dgvm`. Because the entire SUBROUTINE
body is wrapped inside `IF (ok_dgvm) THEN ... END IF` (probe_chain.F90:1426),
turning the flag off makes cover a no-op. The four `_MODES` arms rotate the
flag together with three distinct delta-stress draws so the donor / recipient
branches of the dilution loop both fire under at least one arm:

| `mode_index` | arm_name              | `ok_dgvm` | delta-stress draw |
|:-:|:----------------------|:---------:|:------------------|
| 0 | `arm_dgvm_balanced`   | 1 | `veget_cov_max := veget_cov_max_old` (near-zero delta — most rescales degenerate) |
| 1 | `arm_dgvm_donor_heavy`| 1 | 4 natural PFTs scaled down by 0.5 (donor cluster fires) |
| 2 | `arm_dgvm_recip_heavy`| 1 | 4 natural PFTs scaled up by 1.5 (recipient cluster fires) |
| 3 | `arm_static_no_op`    | 0 | body is gated off; all ports pass through unchanged |

## INTENT surface

Extracted from the F90 dummy-arglist (`probe_chain.F90:1372-1394`):

* **INTENT(in)** (3 ports): `cn_ind`, `ind`, `veget_cov_max_old`.
* **INTENT(inout)** (15 ports — the OUTPUT_PORTS list):
  `lai`, `litter`, `carbon`, `biomass`, `veget_cov_max`, `turnover_daily`,
  `bm_to_litter`, `co2_to_bm`, `co2_fire`, `resp_hetero`, `resp_hetero_litter`,
  `resp_hetero_soil`, `resp_maint`, `resp_growth`, `gpp_daily`.

Quirk: `lai` is in the source arglist as INTENT(inout) but the body never
reads or writes it. The atomic probe carries it for arglist symmetry and the
JAX op passes it through unchanged.

`co2_fire` is also INTENT(inout) per the source — the K-cycle reconciliation
docs cited at `_cover_full_state` (jax_composer.py:1226-1231) flag this as a
distinguishing point: the chain composer threads `co2_fire` as an explicit
extra arg because ChainState did not carry it as a field. In this standalone
atomic surface `co2_fire` is just another INTENT(inout) port.

## Port shapes

Pinned shape axes (probe_chain.F90:52-58):
`nvm=13`, `nparts=8`, `nelements=1`, `nlitt=2`, `nlevs=2`, `ncarb=3`.

Rank-5 / rank-4 / rank-3 ports:

* `litter`         — (npts, nlitt, nvm, nlevs, nelements)
* `biomass`        — (npts, nvm, nparts, nelements)
* `turnover_daily` — (npts, nvm, nparts, nelements)
* `bm_to_litter`   — (npts, nvm, nparts, nelements)
* `carbon`         — (npts, ncarb, nvm)

The remaining INTENT(inout) ports are all (npts, nvm).

## Probe assertions / hard checks

* Header read: `npts`, `nvm`, `ok_dgvm_i`. If `nvm` in the header does not
  match the module `nvm` constant (13), the probe `ERROR STOP 2`s. This is a
  cheap deployment-pin guard.
* Payload reads: each whole-array list-directed `READ(*,*)` checks `ios`; any
  failure `ERROR STOP`s with `'cannot parse stdin payload'`.
* The `histwrite_p` stub is a no-op; `ipslerr_p` is provided for symmetry but
  cover never calls it under well-formed input.

## Building the oracle

```bash
cd atoms/orchidee/cover/source
bash build.sh
```

Lands at `atoms/orchidee/cover/build/oracle_cover`. Object files
(`.o`) and module files (`.mod`) are written into the same `build/` directory.

### Prerequisites

* **gfortran** — Homebrew GCC 15.2.0_1 verified on macOS arm64. Flags:
  `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
  -fallow-argument-mismatch`.
* External-library deps: none. The `ioipsl_para` stub is the only stub.

## Tolerance

Per the dispatch prompt: the JAX-vs-Fortran differential criterion for cover
is `atol=1e-10, rtol=1e-7`, looser than the per-atom 1e-12 criterion used by
simpler ops because cover applies a substantial chain of einsum / where /
divide operations on full chain-state tensors. The criterion is supplied to
the analysis function, not encoded in the atom JSON.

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
        "atoms/orchidee/cover/sampler.json",
        "atoms/orchidee/cover/jax_op.json",
        "atoms/orchidee/cover/oracle.json",
    ))
}
executions = {
    "orchidee-cover-equivalence": Execution.model_validate_json(
        (ROOT / "executions/orchidee-cover-equivalence.json").read_text()
    )
}
run = Run(
    name="orchidee-cover-equivalence-demo",
    run_dir=ROOT / "runs/orchidee-cover-equivalence-demo",
    executions=["orchidee-cover-equivalence"],
    parameter_overrides={
        "orchidee-cover-equivalence": {
            "seed": [0], "npts": [1], "mode_index": [0],
        }
    },
)
execute_run(run, atoms=atoms, executions=executions)
```

## Provenance

Extracted from `/tmp/anyearth-experiments-main/` (read-only `main` worktree):

* Fortran source: `resources/explorations/v1-archived/K-operator-composition/
  rounds/round-005/outputs/composition/probe_chain.F90:1372-1561` and
  `shared_stubs.F90` (for stub interface shape).
* JAX op body: `jax_composer.py:_cover_full_state` (lines 1219-1374) plus
  the `_safe_div` helper.
* No prior standalone atomic scaffolding existed on `main`; this is a new
  extraction.
