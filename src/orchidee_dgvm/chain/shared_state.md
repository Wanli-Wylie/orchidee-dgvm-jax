# DGVM-STOMATE shared-state contract (provisional)

> **Provisional contract, version 1.0** — derived from the round-005
> K-operator-composition materials on `main`. The workbench's chain
> probe MUST either implement this contract verbatim or emit residual
> feedback per §6. This document is the canonical reference that
> `chains/orchidee/dgvm_stomate/sampler.py:stage_field_names(stage)`
> will return in phase D; the workbench's `oracle_chain` driver MUST
> emit the same per-stage field set under the marker protocol declared
> in `WORKBENCH.md`.
>
> The contract is normative in shape, dtype, and per-stage write
> surface; it is **not** normative in numerical content (those are the
> integration test's pass/fail concern, not the schema's).

The chain runs at **nvm=13** with the dimensional constants pinned by
`jax_composer.py` lines 164-172:
`NVM=13, NPARTS=8, NELEMENTS=1, NLITT=2, NLEVS=2, NLEAFAGES=4, NCARB=3, NBPOOLS=7, NBNEIGHB=8`.
Counterparts in `probe_chain.F90` are the module-level `nvm`, `nparts`
… parameters declared in the `probe_chain_dgvm_mod` header (the F90
chain driver `run_dgvm_chain` at lines 1571-1718 carries these
constants implicitly via the `DIMENSION(npts,nvm,…)` shapes).

## §1. Entry state (stage_in)

The entry state is the union of:

1. The full ChainState pytree, declared at `jax_composer.py:99-149`
   (`@dataclasses.dataclass class ChainState`).
2. The per-stage forcing / closure inputs (the `ChainInputs` dataclass
   at `jax_composer.py:1849-1879`), which are read-only and never enter
   the per-stage mutated state.

The runnable closure pertains to (1): the ChainState dataclass defines
the set of fields that flow stage-to-stage. The (2) inputs are
boundary forcings supplied once at chain entry and threaded through
each stage as INTENT(in) kwargs in the F90 driver
(`probe_chain.F90:1571-1614`).

### §1.1 ChainState fields (31 entries)

Every entry below is mirrored in the F90 driver's INTENT(inout) port
list at `probe_chain.F90:1617-1647` unless noted. Shapes use the
constants pinned in §1 preamble.

| # | field | shape | dtype | physical semantic | jax_composer.py | probe_chain.F90 |
|---|-------|-------|-------|-------------------|------------------|------------------|
| 1 | `PFTpresent` | (npts, nvm) | bool | per-cell per-PFT presence flag | 112 | 1618 |
| 2 | `senescence` | (npts, nvm) | bool | per-PFT senescence flag | 113 | 1619 |
| 3 | `RIP_time` | (npts, nvm) | float64 | time since establishment / re-introduction | 115 | 1620 |
| 4 | `age` | (npts, nvm) | float64 | per-PFT mean age | 116 | 1621 |
| 5 | `when_growthinit` | (npts, nvm) | float64 | days since growth init (large_value when uninitialised) | 117 | 1622 |
| 6 | `everywhere` | (npts, nvm) | float64 | spatial presence fraction (DGVM expansion bookkeeping) | 118 | 1623 |
| 7 | `cn_ind` | (npts, nvm) | float64 | crown area per individual | 119 | 1624 |
| 8 | `ind` | (npts, nvm) | float64 | individual density | 120 | 1625 |
| 9 | `fireindex` | (npts, nvm) | float64 | long-term fire-index running mean | 121 | 1626 |
| 10 | `firelitter` | (npts, nvm) | float64 | long-term above-ground litter for fire | 122 | 1627 |
| 11 | `veget_cov_max` | (npts, nvm) | float64 | per-PFT max vegetation cover fraction | 123 | 1635 |
| 12 | `veget_lastlight` | (npts, nvm) | float64 | last-recomputed light-side cover | 124 | 1636 |
| 13 | `woodmass_ind` | (npts, nvm) | float64 | per-individual wood mass | 125 | 1637 |
| 14 | `co2_to_bm` | (npts, nvm) | float64 | CO2 flux into biomass (establish) | 126 | 1638 |
| 15 | `resp_hetero` | (npts, nvm) | float64 | heterotrophic respiration | 127 | 1641 |
| 16 | `resp_hetero_litter` | (npts, nvm) | float64 | hetero respiration, litter component | 128 | 1642 |
| 17 | `resp_hetero_soil` | (npts, nvm) | float64 | hetero respiration, soil component | 129 | 1643 |
| 18 | `resp_maint` | (npts, nvm) | float64 | maintenance respiration | 130 | 1644 |
| 19 | `resp_growth` | (npts, nvm) | float64 | growth respiration | 131 | 1645 |
| 20 | `gpp_daily` | (npts, nvm) | float64 | daily GPP | 132 | 1646 |
| 21 | `height` | (npts, nvm) | float64 | per-PFT mean height | 133 | 1647 |
| 22 | `lai` | (npts, nvm) | float64 | per-PFT leaf area index | 134 | 1615 (`lai_in` INTENT(in)) — see §5 caveat |
| 23 | `biomass` | (npts, nvm, nparts, nelements) | float64 | per-(PFT, part, element) biomass | 136 | 1628 |
| 24 | `bm_to_litter` | (npts, nvm, nparts, nelements) | float64 | biomass-to-litter transfer | 137 | 1629 |
| 25 | `leaf_age` | (npts, nvm, nleafages) | float64 | per-PFT leaf-age cohorts | 138 | 1630 |
| 26 | `leaf_frac` | (npts, nvm, nleafages) | float64 | per-PFT leaf-age fractions | 139 | 1631 |
| 27 | `litter` | (npts, nlitt, nvm, nlevs, nelements) | float64 | per-(litter pool, PFT, level) litter | 140 | 1632 |
| 28 | `dead_leaves` | (npts, nvm, nlitt) | float64 | per-PFT dead-leaf pools | 141 | 1633 |
| 29 | `MatrixA` | (npts, nvm, nbpools, nbpools) | float64 | spinup transition matrix | 142 | 1634 |
| 30 | `carbon` | (npts, ncarb, nvm) | float64 | per-(soil pool, PFT) carbon | 143 | 1639 |
| 31 | `turnover_daily` | (npts, nvm, nparts, nelements) | float64 | daily biomass turnover | 144 | 1640 |
| 32 | `npp_longterm` | (npts, nvm) | float64 | long-term NPP — see §5 caveat | 149 | 1603 (INTENT(inout)) |

**Field count: 32** (29 reals + 2 bools rank-2; plus rank-3, rank-4,
and rank-5 reals). Total matches `output_capture.py:39-72` minus the
two pure-diagnostic outputs (`co2_fire`, `mortality`) which are not in
ChainState; see §4 caveat.

### §1.2 Chain inputs (ChainInputs, read-only)

The following fields enter the chain at stage 0 as boundary forcing /
configuration. They are **read-only** for the chain's duration and are
NOT part of the per-stage shared state; they do not appear in
`stage_field_names(stage)` for any stage. Listed for completeness so
the workbench's stdin reader and the JAX side agree on the input
surface.

Declared at `jax_composer.py:1849-1879` (ChainInputs) and at
`probe_chain.F90:1591-1615` (INTENT(in) ports of `run_dgvm_chain`).

| field | shape | dtype | source-lines |
|-------|-------|-------|--------------|
| `dt` | scalar | float64 | jax:1857 / F90:1592 |
| `one_year` | scalar | float64 | jax:1858 / module-state |
| `litterpart` | (npts, nvm, nlitt) | float64 | jax:1859 / F90:1595 |
| `litterhum_daily` | (npts,) | float64 | jax:1860 / F90:1596 |
| `t2m_daily` | (npts,) | float64 | jax:1861 / F90:1597 |
| `t2m_min_daily` | (npts,) | float64 | jax:1862 / F90:1598 |
| `Tmin_spring_time` | (npts, nvm) | float64 | jax:1863 / F90:1599 |
| `lignin_struc` | (npts, nvm, nlevs) | float64 | jax:1864 / F90:1600 |
| `turnover_longterm` | (npts, nvm, nparts, nelements) | float64 | jax:1865 / F90:1601 |
| `lm_lastyearmax` | (npts, nvm) | float64 | jax:1866 / F90:1602 |
| `neighbours` | (npts, nbneighb) | int32 | jax:1867 / F90:1604 |
| `resolution` | (npts, 2) | float64 | jax:1868 / F90:1605 |
| `need_adjacent` | (npts, nvm) | bool | jax:1869 / F90:1606 |
| `herbivores` | (npts, nvm) | float64 | jax:1870 / F90:1607 |
| `precip_annual` | (npts,) | float64 | jax:1871 / F90:1608 |
| `gdd0` | (npts,) | float64 | jax:1872 / F90:1609 |
| `avail_tree` | (npts,) | float64 | jax:1873 / F90:1610 |
| `avail_grass` | (npts,) | float64 | jax:1874 / F90:1611 |
| `regenerate` | (npts, nvm) | float64 | jax:1875 / F90:1612 |
| `maxfpc_lastyear` | (npts, nvm) | float64 | jax:1876 / F90:1613 |
| `fpc_max` | (npts, nvm) | float64 | jax:1877 / F90:1614 |

Plus the mode-flag scalars (`ok_dgvm`, `lpj_gap_const_mort`,
`ok_herbivores`, `disable_fire`, `spinup_analytic`, `treat_expansion`,
`expansion_mode`) at `jax_composer.py:1891-1897`. These are sweep
dimensions in the execution, not state.

## §2. Stage-by-stage field families

For each of the 9 stages the table below lists:

- **WRITTEN**: ChainState fields that the stage's leaf may mutate (the
  fields appearing in the leaf's `dataclasses.replace(state, …)`
  return at the end of the leaf, cross-checked against the F90
  SUBROUTINE's INTENT(inout) / INTENT(out) ports).
- **READ**: ChainState fields the stage reads but does not mutate.
- **INVARIANT**: the complement (carried through unchanged).

The WRITTEN tuples below are the **canonical answer to
`sampler.stage_field_names(stage)`** in phase D, except phase D
returns the *full* ChainState field tuple at each stage so that the
post-stage emission is shape-equivalent to the entry state (§3); the
WRITTEN tuple is the subset that may *differ* from the previous
stage. Both lists are useful for per-field diff narrowing.

### §2.0 stage_00_fire

- Source: `_fire_wrapper` at `jax_composer.py:603-747`;
  `SUBROUTINE fire` at `probe_chain.F90:301-456`.
- F90 INTENT(inout) ports: `fireindex`, `firelitter`, `biomass`, `ind`,
  `litter`, `dead_leaves`, `bm_to_litter`, `MatrixA`
  (`probe_chain.F90:314-321`). Note: `co2_fire` is INTENT(out) on F90
  fire but is NOT a ChainState field; it is returned as a separate
  diagnostic via `fire_wrapper` (jax) and `co2_fire_out` (F90).
- **WRITTEN (8)**: `("fireindex", "firelitter", "biomass", "ind", "litter", "dead_leaves", "bm_to_litter", "MatrixA")`
  — see `jax_composer.py:736-746` (the `dataclasses.replace` call).
  `MatrixA` is written only when `spinup_analytic=True`
  (jax_composer.py:728-732 / probe_chain.F90:436-441); otherwise it
  passes through. In the pilot `spinup_analytic=.FALSE.`, but the
  contract carries it as WRITTEN since the leaf has write access.
- **READ**: `veget_cov_max` (jax:622 indirectly via fire's
  per-PFT loop; F90:312).
- **INVARIANT**: all other 23 ChainState fields.

### §2.1 stage_01_kill_fire

- Source: `_kill_full_state` at `jax_composer.py:782-898`;
  `SUBROUTINE kill` at `probe_chain.F90:475-576`.
- F90 INTENT(inout) ports: `senescence`, `PFTpresent`, `cn_ind`, `ind`,
  `RIP_time`, `age`, `when_growthinit`, `everywhere`, `veget_cov_max`,
  `npp_longterm`, `leaf_age`, `leaf_frac`, `biomass`, `bm_to_litter`
  (`probe_chain.F90:483-496`).
- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`
  — see `jax_composer.py:882-897`.
- **READ**: `lai` (jax:770 ad-hoc placeholder, threaded via the chain
  driver; F90:481). `lm_lastyearmax` is read but lives in
  ChainInputs, not state.
- **INVARIANT**: all other 17 ChainState fields.

### §2.2 stage_02_gap

- Source: `_gap_full_state` at `jax_composer.py:901-1029`;
  `SUBROUTINE gap` at `probe_chain.F90:582-694`.
- F90 INTENT(inout) ports: `biomass`, `ind`, `bm_to_litter`
  (`probe_chain.F90:595-597`); INTENT(out): `mortality` (594, but
  `mortality` is a chain-internal diagnostic, not a ChainState field).
- **WRITTEN (3)**: `("biomass", "ind", "bm_to_litter")` — see
  `jax_composer.py:1023-1028`.
- **READ**: `PFTpresent`, `npp_longterm` (the latter via chain-side;
  source has it as INTENT(in) at F90:588).
- **INVARIANT**: all other 28 ChainState fields.

### §2.3 stage_03_kill_gap

Same shape as §2.1 (kill is the same SUBROUTINE called with
`whichroutine='gap'`). Identical WRITTEN tuple.

- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`.

### §2.4 stage_04_light

- Source: `_light_dgvm` at `jax_composer.py:1054-1184`;
  `SUBROUTINE light` at `probe_chain.F90:700-899`.
- F90 INTENT(inout) ports: `ind`, `biomass`, `veget_lastlight`,
  `bm_to_litter`, `mortality` (`probe_chain.F90:712-716`). `mortality`
  is INTENT(inout) on F90 light but the body never writes to it (see
  `jax_composer.py:1955-1962` for the comment documenting this F90
  mis-declaration). The JAX driver discards light's `mortality_light`
  return and threads `mortality_gap` into establish.
- **WRITTEN (4)**: `("biomass", "ind", "bm_to_litter", "veget_lastlight")`
  — see `jax_composer.py:1177-1183`.
- **READ**: `PFTpresent`, `cn_ind`, `lai`, `veget_cov_max`.
- **INVARIANT**: all other 27 ChainState fields.

### §2.5 stage_05_kill_light

Same as §2.1, §2.3.

- **WRITTEN (14)**: `("biomass", "ind", "PFTpresent", "cn_ind", "senescence", "RIP_time", "age", "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm", "leaf_age", "leaf_frac", "bm_to_litter")`.

### §2.6 stage_06_establish

- Source: `establish_wrapper` at `jax_composer.py:1535-1842`;
  `SUBROUTINE establish` at `probe_chain.F90:910-1319`.
- F90 INTENT(inout) ports: `leaf_age`, `leaf_frac`, `ind`, `biomass`,
  `age`, `everywhere`, `co2_to_bm`, `woodmass_ind`, `bm_to_litter`
  (`probe_chain.F90:935-943`).
- **WRITTEN (9)**: `("biomass", "ind", "age", "everywhere", "co2_to_bm", "woodmass_ind", "bm_to_litter", "leaf_age", "leaf_frac")`
  — see `jax_composer.py:1831-1842`.
- **READ**: `PFTpresent` (passed as `PFTpresent_in`), `cn_ind`, `lai`,
  `npp_longterm`, `veget_cov_max`. `mortality` from stage_02 is read
  but is not a ChainState field.
- **INVARIANT**: all other 22 ChainState fields.

### §2.7 stage_07_crown

- Source: `_crown_full_state` at `jax_composer.py:1187-1216`;
  `SUBROUTINE crown` at `probe_chain.F90:1325-1363`.
- F90 INTENT(out) for `cn_ind` (1331); INTENT(inout) for
  `veget_cov_max` and `height` (1332-1333). NOTE: `veget_cov_max` is
  declared INTENT(inout) by F90 crown but the SUBROUTINE body
  (lines 1342-1362) never writes to it — see §5 caveat.
- **WRITTEN (2)**: `("cn_ind", "height")` — see
  `jax_composer.py:1216`. The contract treats `veget_cov_max` as
  INVARIANT here despite the F90 INTENT(inout) declaration; this
  matches the actual mutation surface.
- **READ**: `PFTpresent`, `ind`, `biomass`, `woodmass_ind`.
- **INVARIANT**: all other 26 ChainState fields.

### §2.8 stage_08_cover

- Source: `_cover_full_state` at `jax_composer.py:1219-1374`;
  `SUBROUTINE cover` at `probe_chain.F90:1372-1561`.
- F90 INTENT(inout) ports: `lai`, `litter`, `carbon`, `biomass`,
  `veget_cov_max`, `turnover_daily`, `bm_to_litter`, `co2_to_bm`,
  `co2_fire`, `resp_hetero`, `resp_hetero_litter`, `resp_hetero_soil`,
  `resp_maint`, `resp_growth`, `gpp_daily`
  (`probe_chain.F90:1380-1394`). `co2_fire` is the per-cell fire
  diagnostic, threaded as a kwarg in JAX (`jax_composer.py:1222-1232`)
  rather than being a ChainState field.
- **WRITTEN (13)**: `("biomass", "litter", "carbon", "veget_cov_max", "turnover_daily", "bm_to_litter", "co2_to_bm", "resp_hetero", "resp_hetero_litter", "resp_hetero_soil", "resp_maint", "resp_growth", "gpp_daily")`
  — see `jax_composer.py:1358-1373`.
- The K-side wrapper **does not** write to `lai` despite the F90
  INTENT(inout) declaration; the JAX composer carries `lai` as INVARIANT
  through cover (cover's `lai` mutation arises only in the non-DGVM
  branch the pilot does not exercise; see §5 caveat).
- **READ**: `cn_ind`, `ind`. `veget_cov_max_old` is a chain-internal
  snapshot taken at chain entry (`jax_composer.py:1904`), not a
  ChainState field.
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
caveat (cover's INTENT(inout) on `lai` is for non-DGVM only).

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
divergences; they are not what the workbench emits per stage.

Recommended canonical order (matches `output_capture.py:39-72` minus
the two non-ChainState diagnostics):

```
PFTpresent, senescence, RIP_time, age, when_growthinit, everywhere,
cn_ind, ind, fireindex, firelitter, biomass, bm_to_litter, leaf_age,
leaf_frac, litter, dead_leaves, MatrixA, veget_cov_max,
veget_lastlight, woodmass_ind, co2_to_bm, carbon, turnover_daily,
resp_hetero, resp_hetero_litter, resp_hetero_soil, resp_maint,
resp_growth, gpp_daily, height, npp_longterm, lai
```

(`output_capture.py:39-72` lists 32 entries; 30 are ChainState fields
in that exact order, then 2 trailing diagnostics. To get the 32
ChainState fields, replace the trailing `co2_fire, mortality` with
`npp_longterm, lai`, which the round-005 stdout schema omits because
the original chain probe only emitted post-cover diagnostics; the
chain-level per-stage probe MUST include them.)

## §4. Final state (stage_08_cover, alias `stage_out`)

The final state is shape-identical to the entry state: same 32
ChainState fields, same shapes, same dtypes. Equivalence is evaluated
**field-by-field** at the final boundary using the round-005
tolerance criterion (§6 of `iteration/diff_harness.py:55-58`):

- `ABS_TOL = 1e-10`
- `REL_TOL = 1e-7`
- pass criterion: `max_abs <= ABS_TOL OR max_rel <= REL_TOL` per field

For DGVM-chain-level equivalence the same per-field criterion is
applied at *each* stage boundary (`stage_00_fire` through
`stage_08_cover`), not only at the final boundary, so per-stage
attribution is possible when divergence emerges.

### §4.1 Non-state diagnostics (NOT part of the contract)

The round-005 chain driver also returns two diagnostics outside the
ChainState (`jax_composer.py:1996`):

- `co2_fire` — fire-side CO2 diagnostic, INTENT(out) on F90 fire
  (`probe_chain.F90:313`) and INTENT(inout) on F90 cover
  (`probe_chain.F90:1388`). The K-side wrapper threads it via a
  separate kwarg, not via ChainState.
- `mortality` — per-PFT mortality rate from gap (and the
  body-of-light-never-mutates-mortality F90 mis-declaration; see §5
  caveat 4).

These are not in `stage_field_names(stage)` returned by the sampler.
If the workbench emits them per stage, they are *extra* fields and
trigger a §6.2 soft disagreement (RESIDUAL.md entry, build does not
fail).

## §5. Field provenance and known disagreements

This section is normative for the workbench. Each entry records a
known divergence between Python (`jax_composer.py:ChainState`) and
Fortran (`probe_chain.F90` SUBROUTINE INTENT declarations); the
workbench MUST preserve them (do not "fix" them in the workbench's
Fortran) and the per-stage emission MUST honour the contract's
WRITTEN annotation rather than the F90 INTENT declaration where they
diverge.

### §5.1 `npp_longterm` — INTENT(in) at chain entry, INTENT(inout) on kill

- **Python**: ChainState field at `jax_composer.py:149` with the
  comment at lines 145-148 noting kill mutates it in non-DGVM mode.
- **Fortran chain driver**: `probe_chain.F90:1603` declares
  `npp_longterm` INTENT(inout) at the chain boundary.
- **Fortran kill SUBROUTINE**: `probe_chain.F90:492` declares
  INTENT(inout); mutation gated by
  `IF (.NOT. is_tree(j) .AND. .NOT. lpj_gap_const_mort)` at
  `probe_chain.F90:520-524`.
- **Pilot regime**: `ok_dgvm=.TRUE.`, `lpj_gap_const_mort=.FALSE.` —
  the mutation path is reachable only when both gates open, which they
  do not in the pilot. Carry as state for compositional symmetry.

### §5.2 `lai` — INTENT(in) on kill/light/establish, INTENT(inout) on cover (DGVM-inactive)

- **Python**: ChainState field at `jax_composer.py:134`.
- **Fortran chain driver**: `probe_chain.F90:1615` declares `lai_in`
  INTENT(in); the driver maintains a local `lai_local` (line 1655)
  that is passed INTENT(inout) into the cover call only
  (line 1712).
- **K-side wrapper**: `_cover_full_state` does NOT write `lai` (see
  `jax_composer.py:1358-1373`). The lai mutation in lpj_cover.f90
  arises only in branches not exercised by the DGVM pilot.
- **Contract treatment**: `lai` is in the entry state, threaded
  through every stage as INVARIANT in the pilot. If the workbench
  emits a post-cover `lai` that differs from entry, the build fails
  hard (§6.1) because that would indicate the F90 cover entered a
  branch the JAX side does not implement.

### §5.3 `veget_cov_max` — F90 INTENT(inout) on crown, never written

- **Fortran**: `probe_chain.F90:1332` declares `veget_cov_max`
  INTENT(inout) on crown.
- **F90 SUBROUTINE body**: `probe_chain.F90:1342-1362` does not write
  to `veget_cov_max` — only reads `PFTpresent`, `ind`, `biomass`,
  `woodmass_ind` and writes `cn_ind` and `height`.
- **K-side wrapper**: `_crown_full_state` consistently writes only
  `cn_ind` and `height` (`jax_composer.py:1216`).
- **Contract treatment**: WRITTEN = `("cn_ind", "height")`. The F90
  INTENT(inout) declaration is over-broad; the workbench MUST NOT
  emit a delta on `veget_cov_max` at stage_07_crown.

### §5.4 `mortality` — F90 INTENT(inout) on light, never written

- **Fortran**: `probe_chain.F90:716` declares `mortality`
  INTENT(inout) on light.
- **F90 SUBROUTINE body**: `probe_chain.F90:700-899` never writes
  `mortality`; only computes a local `light_death` array
  (line 770).
- **Chain semantics**: the `mortality` consumed by establish (stage 6)
  is gap's (stage 2) output, threaded by the chain driver
  (`jax_composer.py:1976`).
- **Contract treatment**: `mortality` is not in ChainState. If the
  workbench emits it as a per-stage state field, it is a §6.2 soft
  disagreement.

### §5.5 `co2_fire` — INTENT(out) on fire, INTENT(inout) on cover

- **Fortran**: `probe_chain.F90:313` (fire INTENT(out));
  `probe_chain.F90:1388` (cover INTENT(inout)).
- **Python**: not a ChainState field; threaded through cover via the
  `co2_fire` kwarg (`jax_composer.py:1222-1232, 1304, 1349`).
- **Known incomplete**: `NOTES.md §5` documents that the K-side cover
  omits the `co2_fire` dilution rescale term. This is a known
  numerical caveat, NOT a schema disagreement. Per-field equivalence
  at the chain level will surface it if a sample exercises a
  cover-delta-positive cell.
- **Contract treatment**: not in ChainState; treat like §4.1.

### §5.6 Reshape order — Fortran column-major

The F90 probe emits each section in Fortran (column-major) flatten
order; the parser at `output_capture.py:186` uses `reshape(…, order="F")`.
The JAX side is in C order (row-major). The workbench MUST emit each
field in Fortran column-major order; the chain's `oracle.py` parser
MUST reshape with `order="F"`. This is a wire-format invariant, not a
shape invariant; the post-reshape ndarrays compare element-wise in
their declared shapes.

### §5.7 Booleans on the wire — emitted as int 0/1

- `PFTpresent` and `senescence` are Python `bool` in ChainState
  (`jax_composer.py:112-113`) but the F90 probe emits them via
  `MERGE(1, 0, ...)` as int32 sections
  (`output_capture.py:75 INTEGER_SECTIONS`).
- **Contract treatment**: dtype on the wire is int32; dtype in the
  shared-state dict is bool. `oracle.py` MUST cast 0/1 → bool when
  building the shared-state dict so per-field equality holds.

## §6. Disagreement protocol

When the workbench's source reality disagrees with this contract, the
disagreement is surfaced (not silently absorbed). The workbench's
`build.sh` is the enforcement point.

### §6.1 Hard disagreements (build fails)

The build script MUST exit non-zero (and refuse to produce
`oracle_chain`) on:

1. **Missing required field** in the workbench's per-stage emission —
   if `stage_field_names(stage)` lists a field that the workbench
   does not emit at that stage section.
2. **Shape mismatch** — emitted field's flat length, after reshape,
   does not match this contract's declared shape (e.g., `litter`
   emitted with rank 4 instead of rank 5).
3. **Dtype mismatch with semantic change** — e.g., `PFTpresent`
   emitted as float64 instead of int32, or `cn_ind` emitted as int32.
   (int32 ↔ bool is allowed for `PFTpresent` / `senescence` per §5.7.)
4. **Stage order disagreement** — workbench emits stages in an order
   other than the 9 in `CHAIN_STAGES` (`sampler.py:34-44`).
5. **lai mutation at stage_08_cover** in the DGVM pilot regime
   (§5.2). This indicates the F90 cover entered a non-DGVM branch the
   JAX side does not implement.

### §6.2 Soft disagreements (RESIDUAL.md entry, build proceeds)

The build script MUST write a `RESIDUAL.md` document next to
`build.sh` inside the extracted workbench listing each soft
disagreement. The build does not fail on these:

1. **Extra field** — the workbench emits a per-stage field that is
   not in this contract's ChainState (e.g., the chain probe also
   emits `co2_fire` per-stage; that becomes a RESIDUAL entry).
2. **Extra diagnostic** — a stage emits a non-ChainState diagnostic
   (mortality, light_death). These are recorded but do not alter the
   per-stage shared state.
3. **WRITTEN-set extension** — the workbench mutates a field at a
   stage where this contract marks the field INVARIANT, but the
   mutation is consistent with the F90 INTENT(inout) declaration. The
   contract treats these as soft; per-field equivalence will surface
   any numerical impact.
4. **Stage alias** — the workbench labels a stage section with a name
   other than the `stage_NN_<op>` convention but the per-section
   content matches.

Each RESIDUAL.md entry MUST record:

- field name (or stage name)
- expected per this contract (shape / dtype / WRITTEN-set membership)
- observed in the workbench's emission
- a short note on whether it is benign or whether the contract should
  be amended

### §6.3 Contract versioning

Each non-cosmetic contract revision bumps the version (1.0 → 1.1 →
…). Old versions remain in this document as a struck-out history
appendix; only the latest is binding. RESIDUAL.md entries that
recommend a contract change drive the next bump.

The current version: **1.0** (initial provisional contract derived
from round-005 K-operator-composition materials).

### §6.4 Workflow

1. The workbench bundle is built (per `WORKBENCH.md`).
2. `build.sh` runs the workbench's chain probe over a small sanity
   input (e.g., `npts=2, seed=0`) and parses its stdout.
3. The parser compares the field set per stage against
   `sampler.stage_field_names(stage)` (this contract's §2/§3).
4. Hard disagreements → exit non-zero with diagnostic; oracle_chain
   not installed into `chains/orchidee/dgvm_stomate/build/`.
5. Soft disagreements → recorded in RESIDUAL.md; oracle_chain
   installed; subsequent chain-equivalence runs proceed.

## §7. References

- `jax_composer.py:99-149` — ChainState dataclass (32 fields).
- `jax_composer.py:1849-1879` — ChainInputs dataclass (chain-entry
  boundary forcings).
- `jax_composer.py:1887-1996` — `run_dgvm_chain` driver (9-stage
  routing).
- `jax_composer.py:603-1842` — per-stage wrappers (fire 603, kill
  782, gap 901, light 1054, crown 1187, cover 1219, establish 1535).
- `probe_chain.F90:1571-1718` — `SUBROUTINE run_dgvm_chain` driver.
- `probe_chain.F90:301-1561` — per-stage F90 SUBROUTINEs (fire 301,
  kill 475, gap 582, light 700, establish 910, crown 1325,
  cover 1372).
- `NOTES.md §2` (round-005 composition author notes) — chain-entry
  contract derivation.
- `NOTES.md §6.3` — derived chain-entry field table.
- `NOTES.md §6.4` — notable contract decisions (npp_longterm, lai,
  mortality, litterpart, MatrixA, carbon).
- `iteration/diff_harness.py:55-58` — tolerance constants
  (ABS_TOL=1e-10, REL_TOL=1e-7) and the pass criterion at line 229.
- `output_capture.py:39-72` — per-section emission order in stdout.
- `output_capture.py:114-163` — declared per-section shapes.
- `output_capture.py:75` — bool-as-int32 wire convention.
- `sampler/generator.py:71-82` — mode-flag defaults.
- `chains/orchidee/dgvm_stomate/sampler.py:34-58` — CHAIN_STAGES,
  LEAF_OPERATORS, and the entry-state TODO that this contract
  resolves.
- `chains/orchidee/dgvm_stomate/WORKBENCH.md` — instrumentation
  marker protocol (the wire side of this contract).
