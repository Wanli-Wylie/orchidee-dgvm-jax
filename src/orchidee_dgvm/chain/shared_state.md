# DGVM-STOMATE shared-state contract

> **Contract, version 1.0**
>
> This document is the authoritative specification of the `ChainState`
> pytree that the JAX chain threads stage-to-stage. It defines the 32
> field names, their shapes and dtypes, and which fields each stage may
> mutate. It is normative in shape, dtype, and per-stage write surface;
> it is **not** normative in numerical content (those are the
> integration test's pass/fail concern, not the schema's).

The chain runs at **nvm=13** with the dimensional constants:
`NVM=13, NPARTS=8, NELEMENTS=1, NLITT=2, NLEVS=2, NLEAFAGES=4, NCARB=3, NBPOOLS=7, NBNEIGHB=8`.

## §1. Entry state (stage_in)

The entry state is the union of:

1. The full ChainState pytree (`ChainState` dataclass in
   `orchidee_dgvm.chain.state`). The 32 fields that flow
   stage-to-stage are defined here.
2. The per-stage forcing / closure inputs (`ChainInputs` dataclass),
   which are read-only and never enter the per-stage mutated state.

The ChainState dataclass defines the set of fields that flow
stage-to-stage. The ChainInputs are boundary forcings supplied once at
chain entry and threaded through each stage as keyword arguments.

### §1.1 ChainState fields (32 entries)

Shapes use the constants pinned in the §1 preamble.

| # | field | shape | dtype | physical semantic |
|---|-------|-------|-------|-------------------|
| 1 | `PFTpresent` | (npts, nvm) | bool | per-cell per-PFT presence flag |
| 2 | `senescence` | (npts, nvm) | bool | per-PFT senescence flag |
| 3 | `RIP_time` | (npts, nvm) | float64 | time since establishment / re-introduction |
| 4 | `age` | (npts, nvm) | float64 | per-PFT mean age |
| 5 | `when_growthinit` | (npts, nvm) | float64 | days since growth init (large_value when uninitialised) |
| 6 | `everywhere` | (npts, nvm) | float64 | spatial presence fraction (DGVM expansion bookkeeping) |
| 7 | `cn_ind` | (npts, nvm) | float64 | crown area per individual |
| 8 | `ind` | (npts, nvm) | float64 | individual density |
| 9 | `fireindex` | (npts, nvm) | float64 | long-term fire-index running mean |
| 10 | `firelitter` | (npts, nvm) | float64 | long-term above-ground litter for fire |
| 11 | `veget_cov_max` | (npts, nvm) | float64 | per-PFT max vegetation cover fraction |
| 12 | `veget_lastlight` | (npts, nvm) | float64 | last-recomputed light-side cover |
| 13 | `woodmass_ind` | (npts, nvm) | float64 | per-individual wood mass |
| 14 | `co2_to_bm` | (npts, nvm) | float64 | CO2 flux into biomass (establish) |
| 15 | `resp_hetero` | (npts, nvm) | float64 | heterotrophic respiration |
| 16 | `resp_hetero_litter` | (npts, nvm) | float64 | hetero respiration, litter component |
| 17 | `resp_hetero_soil` | (npts, nvm) | float64 | hetero respiration, soil component |
| 18 | `resp_maint` | (npts, nvm) | float64 | maintenance respiration |
| 19 | `resp_growth` | (npts, nvm) | float64 | growth respiration |
| 20 | `gpp_daily` | (npts, nvm) | float64 | daily GPP |
| 21 | `height` | (npts, nvm) | float64 | per-PFT mean height |
| 22 | `lai` | (npts, nvm) | float64 | per-PFT leaf area index |
| 23 | `biomass` | (npts, nvm, nparts, nelements) | float64 | per-(PFT, part, element) biomass |
| 24 | `bm_to_litter` | (npts, nvm, nparts, nelements) | float64 | biomass-to-litter transfer |
| 25 | `leaf_age` | (npts, nvm, nleafages) | float64 | per-PFT leaf-age cohorts |
| 26 | `leaf_frac` | (npts, nvm, nleafages) | float64 | per-PFT leaf-age fractions |
| 27 | `litter` | (npts, nlitt, nvm, nlevs, nelements) | float64 | per-(litter pool, PFT, level) litter |
| 28 | `dead_leaves` | (npts, nvm, nlitt) | float64 | per-PFT dead-leaf pools |
| 29 | `MatrixA` | (npts, nvm, nbpools, nbpools) | float64 | spinup transition matrix |
| 30 | `carbon` | (npts, ncarb, nvm) | float64 | per-(soil pool, PFT) carbon |
| 31 | `turnover_daily` | (npts, nvm, nparts, nelements) | float64 | daily biomass turnover |
| 32 | `npp_longterm` | (npts, nvm) | float64 | long-term NPP — see §5 caveat |

**Field count: 32** (29 reals + 2 bools rank-2; plus rank-3, rank-4,
and rank-5 reals).

### §1.2 Chain inputs (ChainInputs, read-only)

The following fields enter the chain at stage 0 as boundary forcing /
configuration. They are **read-only** for the chain's duration and are
NOT part of the per-stage shared state; they do not appear in
`sampler.stage_field_names(stage)` for any stage.

| field | shape | dtype |
|-------|-------|-------|
| `dt` | scalar | float64 |
| `one_year` | scalar | float64 |
| `litterpart` | (npts, nvm, nlitt) | float64 |
| `litterhum_daily` | (npts,) | float64 |
| `t2m_daily` | (npts,) | float64 |
| `t2m_min_daily` | (npts,) | float64 |
| `Tmin_spring_time` | (npts, nvm) | float64 |
| `lignin_struc` | (npts, nvm, nlevs) | float64 |
| `turnover_longterm` | (npts, nvm, nparts, nelements) | float64 |
| `lm_lastyearmax` | (npts, nvm) | float64 |
| `neighbours` | (npts, nbneighb) | int32 |
| `resolution` | (npts, 2) | float64 |
| `need_adjacent` | (npts, nvm) | bool |
| `herbivores` | (npts, nvm) | float64 |
| `precip_annual` | (npts,) | float64 |
| `gdd0` | (npts,) | float64 |
| `avail_tree` | (npts,) | float64 |
| `avail_grass` | (npts,) | float64 |
| `regenerate` | (npts, nvm) | float64 |
| `maxfpc_lastyear` | (npts, nvm) | float64 |
| `fpc_max` | (npts, nvm) | float64 |

Plus the mode-flag scalars (`ok_dgvm`, `lpj_gap_const_mort`,
`ok_herbivores`, `disable_fire`, `spinup_analytic`, `treat_expansion`,
`expansion_mode`). These are sweep dimensions in the execution, not
state.

## §2. Stage-by-stage field families

For each of the 9 stages the table below lists:

- **WRITTEN**: ChainState fields that the stage's leaf may mutate (the
  fields appearing in the leaf's `dataclasses.replace(state, …)`
  return at the end of the leaf).
- **READ**: ChainState fields the stage reads but does not mutate.
- **INVARIANT**: the complement (carried through unchanged).

The WRITTEN tuples below are the **canonical answer to
`sampler.stage_field_names(stage)`** in phase D, except phase D
returns the *full* ChainState field tuple at each stage so that the
post-stage emission is shape-equivalent to the entry state (§3); the
WRITTEN tuple is the subset that may *differ* from the previous
stage. Both lists are useful for per-field diff narrowing.

### §2.0 stage_00_fire

- Source: `orchidee_dgvm.chain.fire` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE fire`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `fireindex`,
  `firelitter`, `biomass`, `ind`, `litter`, `dead_leaves`,
  `bm_to_litter`, `MatrixA`. Note: `co2_fire` is a separate
  diagnostic return value, NOT a ChainState field.
- **WRITTEN (8)**: `("fireindex", "firelitter", "biomass", "ind", "litter", "dead_leaves", "bm_to_litter", "MatrixA")`
  `MatrixA` is written only when `spinup_analytic=True`; otherwise it
  passes through. The contract carries it as WRITTEN since the leaf
  has write access.
- **READ**: `veget_cov_max`.
- **INVARIANT**: all other 23 ChainState fields.

### §2.1 stage_01_kill_fire

- Source: `orchidee_dgvm.chain.kill` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE kill`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `senescence`,
  `PFTpresent`, `cn_ind`, `ind`, `RIP_time`, `age`,
  `when_growthinit`, `everywhere`, `veget_cov_max`, `npp_longterm`,
  `leaf_age`, `leaf_frac`, `biomass`, `bm_to_litter`.
- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`
- **READ**: `lai`. `lm_lastyearmax` is read but lives in
  ChainInputs, not state.
- **INVARIANT**: all other 17 ChainState fields.

### §2.2 stage_02_gap

- Source: `orchidee_dgvm.chain.gap` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE gap`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `biomass`,
  `ind`, `bm_to_litter`. `mortality` is a chain-internal diagnostic,
  not a ChainState field.
- **WRITTEN (3)**: `("biomass", "ind", "bm_to_litter")`
- **READ**: `PFTpresent`, `npp_longterm`.
- **INVARIANT**: all other 28 ChainState fields.

### §2.3 stage_03_kill_gap

Same shape as §2.1 (kill is the same SUBROUTINE called with
`whichroutine='gap'`). Identical WRITTEN tuple.

- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`.

### §2.4 stage_04_light

- Source: `orchidee_dgvm.chain.light` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE light`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `ind`, `biomass`,
  `veget_lastlight`, `bm_to_litter`. `mortality` is declared
  INTENT(inout) by the Fortran source but the subroutine body never
  writes to it — see §5 caveat 4. The chain threads `mortality_gap`
  (from stage_02) into establish; light's `mortality_light` return is
  discarded.
- **WRITTEN (4)**: `("biomass", "ind", "bm_to_litter", "veget_lastlight")`
- **READ**: `PFTpresent`, `cn_ind`, `lai`, `veget_cov_max`.
- **INVARIANT**: all other 27 ChainState fields.

### §2.5 stage_05_kill_light

Same as §2.1, §2.3.

- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`.

### §2.6 stage_06_establish

- Source: `orchidee_dgvm.chain.establish` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE establish`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `leaf_age`,
  `leaf_frac`, `ind`, `biomass`, `age`, `everywhere`, `co2_to_bm`,
  `woodmass_ind`, `bm_to_litter`.
- **WRITTEN (9)**: `("biomass", "ind", "age", "everywhere", "co2_to_bm", "woodmass_ind", "bm_to_litter", "leaf_age", "leaf_frac")`
- **READ**: `PFTpresent` (passed as `PFTpresent_in`), `cn_ind`, `lai`,
  `npp_longterm`, `veget_cov_max`. `mortality` from stage_02 is read
  but is not a ChainState field.
- **INVARIANT**: all other 22 ChainState fields.

### §2.7 stage_07_crown

- Source: `orchidee_dgvm.chain.crown` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE crown`.
- Fortran INTENT(out): `cn_ind`; INTENT(inout): `veget_cov_max` and
  `height`. NOTE: `veget_cov_max` is declared INTENT(inout) in the
  Fortran source but the subroutine body never writes to it — see §5
  caveat 3.
- **WRITTEN (2)**: `("cn_ind", "height")` The contract treats
  `veget_cov_max` as INVARIANT here despite the Fortran INTENT(inout)
  declaration; this matches the actual mutation surface.
- **READ**: `PFTpresent`, `ind`, `biomass`, `woodmass_ind`.
- **INVARIANT**: all other 26 ChainState fields.

### §2.8 stage_08_cover

- Source: `orchidee_dgvm.chain.cover` wrapper;
  ORCHIDEE `stomate_lpj.f90 SUBROUTINE cover`.
- Mutated fields (from ORCHIDEE INTENT(inout) ports): `lai`, `litter`,
  `carbon`, `biomass`, `veget_cov_max`, `turnover_daily`,
  `bm_to_litter`, `co2_to_bm`, `co2_fire`, `resp_hetero`,
  `resp_hetero_litter`, `resp_hetero_soil`, `resp_maint`,
  `resp_growth`, `gpp_daily`. `co2_fire` is a per-cell fire
  diagnostic, threaded as a kwarg rather than a ChainState field.
- **WRITTEN (13)**: `("biomass", "litter", "carbon", "veget_cov_max", "turnover_daily", "bm_to_litter", "co2_to_bm", "resp_hetero", "resp_hetero_litter", "resp_hetero_soil", "resp_maint", "resp_growth", "gpp_daily")`
- The JAX wrapper does **not** write `lai` despite the Fortran
  INTENT(inout) declaration; the `lai` mutation in `lpj_cover.f90`
  arises only in branches not exercised by the DGVM pilot — see §5
  caveat 2.
- **READ**: `cn_ind`, `ind`. `veget_cov_max_old` is a chain-internal
  snapshot taken at chain entry, not a ChainState field.
- **INVARIANT**: all other 18 ChainState fields.

### §2.9 Cumulative mutation surface

The union of all 9 WRITTEN tuples (which fields are ever mutated by
any stage) is:

```
biomass, ind, bm_to_litter, PFTpresent, cn_ind, senescence, RIP_time,
age, when_growthinit, everywhere, veget_cov_max, npp_longterm,
leaf_age, leaf_frac, fireindex, firelitter, litter, dead_leaves,
MatrixA, veget_lastlight, co2_to_bm, woodmass_ind, height, carbon,
turnover_daily, resp_hetero, resp_hetero_litter, resp_hetero_soil,
resp_maint, resp_growth, gpp_daily
```

That is 31 of the 32 ChainState fields. The single field never
mutated by any stage in the ok_dgvm pilot is **`lai`** — see §5
caveat 2 (cover's INTENT(inout) on `lai` is for non-DGVM only).

## §3. Per-stage intermediate state

After each stage the shared state is shape-equivalent to the entry
state: the same 32 fields, with the same shapes and dtypes, possibly
mutated values. The chain is **state-preserving in shape**: each leaf
takes a ChainState (or a dict of the same field set) and returns a
ChainState. This follows from each `_<op>_full_state` /
`_<op>_wrapper` ending in
`return dataclasses.replace(state, …mutated_fields…)` —
`dataclasses.replace` preserves the shape of the input dataclass.

This implies `sampler.stage_field_names(stage)` returns the **same
tuple** for every stage (the full 32-field ChainState field name tuple
in a stable canonical order). The WRITTEN tuples in §2 are a per-
stage *subset* used by per-field equivalence to narrow attribution of
divergences.

Canonical field order:

```
PFTpresent, senescence, RIP_time, age, when_growthinit, everywhere,
cn_ind, ind, fireindex, firelitter, biomass, bm_to_litter, leaf_age,
leaf_frac, litter, dead_leaves, MatrixA, veget_cov_max,
veget_lastlight, woodmass_ind, co2_to_bm, carbon, turnover_daily,
resp_hetero, resp_hetero_litter, resp_hetero_soil, resp_maint,
resp_growth, gpp_daily, height, npp_longterm, lai
```

## §4. Final state (stage_08_cover, alias `stage_out`)

The final state is shape-identical to the entry state: same 32
ChainState fields, same shapes, same dtypes. Equivalence is evaluated
**field-by-field** at the final boundary using the tolerance criteria:

- `ABS_TOL = 1e-10`
- `REL_TOL = 1e-7`
- pass criterion: `max_abs <= ABS_TOL OR max_rel <= REL_TOL` per field

For DGVM-chain-level equivalence the same per-field criterion is
applied at *each* stage boundary (`stage_00_fire` through
`stage_08_cover`), not only at the final boundary, so per-stage
attribution is possible when divergence emerges.

### §4.1 Non-state diagnostics (NOT part of the contract)

The chain also returns two diagnostics outside the ChainState:

- `co2_fire` — fire-side CO2 diagnostic. Fortran fire declares it
  INTENT(out); Fortran cover declares it INTENT(inout). The JAX
  wrapper threads it via a separate kwarg, not via ChainState.
- `mortality` — per-PFT mortality rate from gap (light's Fortran
  INTENT(inout) declaration on `mortality` is a mis-declaration; the
  subroutine body never writes it — see §5 caveat 4).

These are not in `stage_field_names(stage)` returned by the sampler.

## §5. Field provenance and known caveats

Each entry records a known divergence between the JAX implementation
and the upstream Fortran SUBROUTINE INTENT declarations in ORCHIDEE
source files (`stomate_lpj.f90`, `lpj_cover.f90`, etc.). The per-stage
WRITTEN annotations in §2 follow the actual mutation surface, not the
Fortran INTENT declarations where they diverge.

### §5.1 `npp_longterm` — INTENT(inout) on kill, mutation gated

- **Fortran kill SUBROUTINE** (`stomate_lpj.f90`): declares
  INTENT(inout); mutation gated by
  `IF (.NOT. is_tree(j) .AND. .NOT. lpj_gap_const_mort)`.
- **Pilot regime**: `ok_dgvm=.TRUE.`, `lpj_gap_const_mort=.FALSE.` —
  the mutation path is reachable only when both gates open, which they
  do not in the pilot. Carried as state for compositional symmetry.

### §5.2 `lai` — INTENT(inout) on cover (DGVM-inactive)

- **Fortran chain driver**: declares `lai_in` INTENT(in); a local
  `lai_local` is passed INTENT(inout) into the cover call only.
- **JAX `cover` wrapper**: does NOT write `lai`. The `lai` mutation in
  `lpj_cover.f90` arises only in branches not exercised by the DGVM
  pilot.
- **Contract treatment**: `lai` is in the entry state, threaded
  through every stage as INVARIANT in the pilot.

### §5.3 `veget_cov_max` — Fortran INTENT(inout) on crown, never written

- **Fortran `crown` SUBROUTINE** (`stomate_lpj.f90`): declares
  `veget_cov_max` INTENT(inout), but the subroutine body only reads
  `PFTpresent`, `ind`, `biomass`, `woodmass_ind` and writes `cn_ind`
  and `height`.
- **JAX `crown` wrapper**: consistently writes only `cn_ind` and
  `height`.
- **Contract treatment**: WRITTEN = `("cn_ind", "height")`. The
  Fortran INTENT(inout) declaration is over-broad.

### §5.4 `mortality` — Fortran INTENT(inout) on light, never written

- **Fortran `light` SUBROUTINE** (`stomate_lpj.f90`): declares
  `mortality` INTENT(inout), but the subroutine body never writes it;
  only computes a local `light_death` array.
- **Chain semantics**: the `mortality` consumed by establish (stage 6)
  is gap's (stage 2) output, threaded by the chain driver.
- **Contract treatment**: `mortality` is not in ChainState.

### §5.5 `co2_fire` — INTENT(out) on fire, INTENT(inout) on cover

- **Fortran**: fire declares INTENT(out); cover declares INTENT(inout).
- **JAX**: not a ChainState field; threaded through cover via the
  `co2_fire` kwarg.
- **Known incomplete**: the JAX cover omits the `co2_fire` dilution
  rescale term. This is a known numerical caveat, not a schema
  disagreement. Per-field equivalence at the chain level will surface
  it if a sample exercises a cover-delta-positive cell.
- **Contract treatment**: not in ChainState; see §4.1.

### §5.6 Booleans — represented as int 0/1 on wire

- `PFTpresent` and `senescence` are Python `bool` in ChainState but
  may be emitted as int32 (0/1) in serialized form.
- **Contract treatment**: dtype in the shared-state dict is bool.
  Parsers MUST cast 0/1 → bool when building the shared-state dict so
  per-field equality holds.

## §6. Contract versioning

Each non-cosmetic contract revision bumps the version (1.0 → 1.1 →
…). The current version is **1.0**.

## §7. References

ORCHIDEE Fortran sources (upstream, not shipped in this repo):

- `stomate_lpj.f90` — SUBROUTINE fire, kill, gap, light, crown, cover,
  establish.
- `lpj_cover.f90` — cover subroutine detail (lai non-DGVM branch,
  co2_fire rescale).

In-repo sources:

- `chain/sampler.py` — `CHAIN_STAGES`, `LEAF_OPERATORS`, and
  `stage_field_names(stage)`.
- `orchidee_dgvm.chain.state` — `ChainState` dataclass (32 fields)
  and `ChainInputs` dataclass (chain-entry boundary forcings).
- `orchidee_dgvm.chain` — per-stage wrappers (fire, kill, gap, light,
  crown, cover, establish) and the `run_dgvm_chain` driver.
