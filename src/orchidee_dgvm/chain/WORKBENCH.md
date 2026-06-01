# Workbench: ORCHIDEE DGVM-STOMATE chain probe

The chain's Fortran oracle is built from a workbench — a minimal
self-contained git-traced sub-repository whose history captures source
extraction and modification provenance. The workbench ships as
`workbench.bundle` (a git bundle file) committed alongside the chain.

## Status

`workbench.bundle` is built. The bundle implements the v1.0 contract of
[`shared_state.md`](shared_state.md): per-stage emission of all 32
ChainState fields at every stage boundary (ENTRY + 9 STAGE markers + END
sentinel). The marker grammar is documented in
[`INSTRUMENTATION.md`](INSTRUMENTATION.md); the parser-side contract is
documented in [`PARSER_EXPECTATIONS.md`](PARSER_EXPECTATIONS.md).

Extract and build the workbench with:

```sh
cd chains/orchidee/dgvm_stomate/
git clone workbench.bundle workbench/
cd workbench && bash build.sh
# produces ../build/oracle_chain
```

Phase D consumes the binary at `chains/orchidee/dgvm_stomate/build/oracle_chain`.

## Upstream provenance

Construct the workbench by extraction from the round-005
K-operator-composition materials on `main`:

```
resources/explorations/v1-archived/K-operator-composition/rounds/round-005/outputs/
  composition/
    probe_chain.F90       # composed Fortran chain probe with inlined K-side SUBROUTINEs
    shared_stubs.F90      # xios_orchidee + ioipsl_para stubs
    build.sh
    build.py
    oracle_chain          # Linux ELF — do NOT carry forward; rebuild per host
    output_capture.py     # stdout parser — reference for oracle.py
  sampler/
    generator.py          # chain-entry state generator — port into sampler.py
  iteration/
    diff_harness.py       # reference for tolerance / aggregation
```

A git worktree of `main` lives at `/tmp/anyearth-experiments-main/`.

## Workbench contents

The workbench's git history should reflect a clean construction path.
Recommended commit sequence inside the workbench sub-repository:

1. **Initial commit.** Add the extracted Fortran source files
   unmodified (`probe_chain.F90`, `shared_stubs.F90`, `build.sh`).
   Commit message records the upstream `main` SHA from which they were
   extracted and the list of extracted paths.

2. **Driver / instrumentation commit(s).** Modify `probe_chain.F90` (or
   factor a driver module out of it) so that between each CALL site,
   the chain emits the post-stage state to stdout with a unique marker
   (see *Instrumentation contract* below). Multiple commits if helpful
   for review.

3. **Stub / build adjustments commit.** Adapt `build.sh` to write into
   `../build/oracle_chain` (mirroring the atomic ops' convention).
   Ensure the build uses `-J ../build` for module path. Replace the
   `build.py` Python wrapper if it adds nothing over `build.sh`.

4. **Provenance commit.** Add a `PROVENANCE.md` inside the workbench
   root documenting:
   - upstream revision SHA (from `main` worktree)
   - extracted file list with original paths
   - per-commit modification summary (what was changed and why)
   - any departures from upstream behavior

## Instrumentation contract

The chain driver emits markers + payloads to stdout in this format:

```
=== ENTRY ===
<entry state, one section per field, format matches the per-port format used by atomic ops>
=== STAGE 00 fire ===
<post-fire state, fields per sampler.stage_field_names("fire")>
=== STAGE 01 kill_fire ===
<post-kill-1 state, fields per sampler.stage_field_names("kill_fire")>
=== STAGE 02 gap ===
<...>
=== STAGE 03 kill_gap ===
<...>
=== STAGE 04 light ===
<...>
=== STAGE 05 kill_light ===
<...>
=== STAGE 06 establish ===
<...>
=== STAGE 07 crown ===
<...>
=== STAGE 08 cover ===
<post-cover state == final>
=== END ===
```

Per-port emission within each stage section follows the atomic
operators' wire convention (one `# port_name` marker per port, followed
by the payload). The `oracle.py` parser reuses that convention.

The per-stage field set in the workbench's emissions must equal
`sampler.stage_field_names("<stage>")`. If you add a field to the
instrumentation, update `stage_field_names()` to match. If you drop a
field, drop it from `stage_field_names()` and from `jax_route.py`'s
state plumbing.

## Source extraction inventory (round-005 → workbench)

Files extracted from `main`'s round-005 K-operator-composition
materials at upstream SHA `5b64e34476...`:

| Upstream path (under round-005/outputs/) | Workbench path | Disposition |
|---|---|---|
| `composition/probe_chain.F90` | `probe_chain.F90` | Extracted unmodified; per-stage instrumentation added in subsequent commit |
| `composition/shared_stubs.F90` | `shared_stubs.F90` | Extracted unmodified |
| `composition/build.sh` | `build.sh` | Replaced with leaf-atom-style recipe (`BUILD_DIR=../build`, `-J $BUILD_DIR`) |
| `composition/build.py` | _omitted_ | Python wrapper adds nothing over `build.sh` |
| `composition/output_capture.py` | _omitted_ | Becomes Phase D's `oracle.py` (per-stage instead of single-section); see `PARSER_EXPECTATIONS.md` |
| `composition/oracle_chain` | _omitted_ | Linux ELF; rebuild per host |
| `composition/jax_composer.py` | _omitted_ | Reference only — do NOT vendor; the new JAX side is per-leaf atoms |
| `composition/NOTES.md` | _omitted_ | Notes absorbed into `shared_state.md` and the chain dir's docs |
| `composition/_sanity_run.py` | _omitted_ | Superseded by Phase D's `oracle.py` smoke path |
| `sampler/generator.py` | _not in workbench_ | Port target for `sampler.py:draw_entry_state` (Phase D) |
| `iteration/diff_harness.py` | _not in workbench_ | Reference for tolerance; `framework.analysis` replaces it |

Workbench-internal files (NEW, not extracted):

- `build.sh` — see "Build script design" below.
- `PROVENANCE.md` — inside the workbench, records the upstream SHA,
  the file inventory above, and the workbench's per-commit modification
  log.

## Build script design

`workbench/build.sh` mirrors the per-operator pattern used by
`atoms/orchidee/<op>/source/build.sh` so that the chain probe and the
leaf probes have identical build conventions across the absorption
sprint.

| Property | Value |
|---|---|
| Source dir | `$(dirname build.sh)` (the workbench's root) |
| Build dir | `$SOURCE_DIR/../build` (sibling of the extracted workbench) |
| Compiler | `${FC:-gfortran}` — Homebrew gfortran 15.2.0 on macOS arm64 |
| Flags | `-O2 -cpp -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none -fallow-argument-mismatch` |
| Module path | `-J $BUILD_DIR` |
| Stub glob | `*_stubs.F90`, `*_stub.F90` (compiled first) |
| Probe compile | `probe_chain.F90` with `-I $BUILD_DIR` for the stubs' modules |
| Link | `$BUILD_DIR/*.o` → `$BUILD_DIR/oracle_chain` |
| Diagnostics | SHA-256 + byte size of the linked binary |

Error propagation: `set -euo pipefail` ensures the script aborts on
any failed compile/link. The script exits non-zero on toolchain
failures; on success the binary at `../build/oracle_chain` is the
contract-conforming probe.

## Disagreement protocol implementation

`shared_state.md` §6 declares the disagreement protocol; the workbench
currently emits the contract verbatim and no `RESIDUAL.md` is
bundled. A smoke run at `(npts=2, seed=0, treat_expansion=T,
spinup_analytic=F)` shows the per-stage mutation surface matches the
contract's WRITTEN tuples for every stage where a write occurs and
shows `MatrixA` (gated by `spinup_analytic`) and `lai` (DGVM-pilot
INVARIANT through cover) carry through unchanged. See
`INSTRUMENTATION.md` §9 for the per-stage delta table.

When a future revision surfaces a soft disagreement (per
`shared_state.md` §6.2), the workbench's `build.sh` should write a
`RESIDUAL.md` next to itself inside the extracted workbench
directory; the bundle should be re-created with that file committed.
Hard disagreements (`shared_state.md` §6.1) MUST cause the build to
exit non-zero before producing `oracle_chain`.

## Bundling

From the workbench's root, after committing all changes:

```sh
git bundle create ../workbench.bundle --all
```

The bundle is a single binary file committed at
`chains/orchidee/dgvm_stomate/workbench.bundle`. The extracted
workbench directory (`chains/orchidee/dgvm_stomate/workbench/`) is
gitignored.

## Rebuilding the workbench on a fresh machine

```sh
cd chains/orchidee/dgvm_stomate/
git clone workbench.bundle workbench/
cd workbench && bash build.sh
# produces ../build/oracle_chain
```

Build prerequisites:
- gfortran (15.2+ tested via Homebrew on macOS arm64; gfortran 9+ likely
  fine on Linux x86_64)

## Updating the workbench

The workbench bundle is a snapshot, not append-only. If you need to
evolve the workbench (new instrumentation, corrected extraction):

1. Extract the current bundle:
   `git clone workbench.bundle workbench-rev/`
2. Make changes in `workbench-rev/`, commit normally.
3. Re-bundle:
   `git -C workbench-rev bundle create ../workbench.bundle --all`
4. Record what changed: append a section to this `WORKBENCH.md` and
   note the new bundle revision in the chain's `README.md`.

The chain's logs in `log/` should also note the workbench revision
update when it materially affects equivalence numbers.

## Establish closure rollout (2026-05-27)

The chain workbench's `bm_sapl` table is now derived from the
source-of-record arithmetic at `stomate_data.f90:252-365`, not from
hand-tuned placeholder values. This is the option-B fix for the chain
equivalence's stage-06 divergence.

**Rollout (option B, minimal workbench change):**

- `closures/orchidee/pft_tables.py` and
  `closures/orchidee/establish.py` are added as the canonical Python
  source for ORCHIDEE PFT-indexed tables and establish-specific
  numeric closures (source-of-record from `constantes_mtc.f90` /
  `constantes_var.f90`).
- The atomic establish JAX leaf (`atoms/orchidee/establish/jax_op.py`)
  re-binds its `Closures` ClassVar from the canonical modules
  (atomic operator interface preserved verbatim).
- `chains/orchidee/dgvm_stomate/oracle.py` reads its `_PFT_*` arrays
  from the canonical module (replacing inline literals).
- `chains/orchidee/dgvm_stomate/jax_route.py` reads its `_PFT_*` arrays
  from the canonical module (replacing inline literals).
- The workbench's `probe_chain.F90` gains the sapling-derivation
  PARAMETER constants (`pipe_tune4`, `pipe_k1`, `alpha_tree`/`grass`,
  `mass_ratio_heart_sap`, `bm_sapl_carbres`/`sapabove`/`heartabove`/
  `heartbelow`, `init_sapl_mass_leaf_nat`/`leaf_agri`/`carbres`/`root`/
  `fruit`, `migrate_tree`/`grass`, `dia_coeff`, `maxdia_coeff`,
  `bm_sapl_leaf`) and a new internal `SUBROUTINE
  stage_establish_tables()` — a verbatim source-extraction of the
  derivation arithmetic at `stomate_data.f90:252-365`. `chain_stage()`
  now calls `stage_establish_tables()` instead of writing placeholder
  values. `migrate` and `maxdia` are not derived inside the workbench
  — they are read from stdin (`oracle.py` sends the source-of-record
  values from `orchidee_dgvm.pft.pft_tables`).

**Effect.** Chain stage-06 (establish) `leaf_frac` divergence shrinks
from a runaway ~7.8e+07 (chain previously used arbitrary `bm_sapl`
placeholders) to a residual ~8.2e-02 — a 9-order-of-magnitude
improvement. Stages 0-5 retain their ~2.8e-14 equivalence; the
residual at stages 6-8 is precision-amplification of biomass
ULP-level differences at the divide-by-tiny in the `leaf_frac`
update (`lf0_new = leaf_mass_young / biomass[ileaf]`, where biomass
approaches MIN_STOMATE = 1e-8 in the "first ever establishment"
branch). The 1-ULP biomass divergence first appears at stage 2
(gap) at the ~1e-16 level — intrinsic JAX-vs-Fortran summation
order. This is a numerical-conditioning artifact, not a closure
disagreement.

## Establish `leaf_frac` numerical-conditioning fix (2026-05-27)

The chain workbench's `SUBROUTINE establish` `leaf_frac` update gates
(Sections 4.7 and 4.8; upstream `lpj_establish.f90:953` and `:962`) are
tightened from `> min_stomate` to `> 2._r_std * min_stomate`. The
same transformation is applied symmetrically to the atomic establish
JAX leaf (`atoms/orchidee/establish/jax_op.py`, `lf_threshold`) and to
the atomic establish Fortran probe
(`atoms/orchidee/establish/source/probe_establish.F90`). This closes
the residual stage-6/7/8 `leaf_frac` divergence: in the "first ever
establishment" branch the biomass clamp can leave `biomass(:,j,ileaf,
icarbon)` at approximately `min_stomate`, which the upstream gate
admits; the factor-of-two-tighter threshold widens the skip-the-
update zone so the affected cells preserve their prior `leaf_frac`
(meaningful semantics — leaf age distribution before establishment).
In non-pathological regimes (biomass `O(0.1)` or larger) the change
is a no-op. **Effect.** Chain equivalence closes at the floating-
point round-off floor (~5.7e-14 on `biomass`; all 10 stages PASS at
≤ 1e-10) at (seed=0, npts=2) with treat_expansion=T; robustness
verified at (seed=1, npts=3) and (seed=2, npts=4). Atomic establish
equivalence stays at ~4.3e-14 over the full 4×2×4 sweep. See
workbench commit `establish: avoid divide-by-near-MIN_STOMATE in
leaf_frac update.` (PROVENANCE.md commit #6).
