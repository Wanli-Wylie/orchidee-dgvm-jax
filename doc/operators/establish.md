> **English** · [中文](../operators-zh/establish.md)

# establish — PFT establishment and sapling recruitment

`establish` implements LPJ-style PFT establishment within ORCHIDEE STOMATE. For each grid point it determines which PFTs can establish given climate constraints and available canopy space, recruits new saplings by adding individuals and their associated biomass, and optionally handles herbivore-driven vegetation changes. It sits at position 5 in the vegetation-dynamics sequence: fire → kill → gap → light → **establish** → crown → cover.

Establishment eligibility is gated by bioclimatic constraints and residual canopy gap fraction. When a PFT is eligible, a fixed sapling density is added to `ind` and sapling biomass is distributed across carbon pools in `biomass`. When `treat_expansion` is active, cover expansion by already-present PFTs is also handled. The `ok_herbivores` arm applies additional herbivore-driven removal on top of the base dynamics.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_establish.py`.

Fortran source-of-record: `SUBROUTINE establish` @ `src_stomate/lpj_establish.f90:100-801`,
ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

---

## Algorithm overview

The operator is a faithful translation of `lpj_establish.f90:100-801`. Four sections are
executed in order.

**§1 — Initialisation** (`:414-444`).  
Computes `tau_eatup = ONE_YEAR / 2` (the herbivore eat-up time scale) and the per-grid-cell
total tree cover `veget_cov_max_tree`.

**§2 — DGVM branch: FPC and everywhere** (`:448-665`, active when `ok_dgvm=True`).  
Computes per-PFT foliage projected cover (`fpc_nat`) from crown area (`cn_ind`),
individual density (`ind`), leaf mass (`lm_lastyearmax`), specific leaf area (`SLA`), and
extinction coefficient (`EXT_COEFF`), within the natural fraction of the grid cell. Derives
`sumfpc` and `sumfpc_wood` (total and tree-only FPC). Calculates the maximum establishment
rates for trees (`estab_rate_max_tree`) and grasses (`estab_rate_max_grass`) as functions of
the climate gate (`precip_annual ≥ PRECIP_CRIT` and `gdd0 ≥ GDD_CRIT_ESTAB`) and the
remaining canopy gap fraction (via `ESTABLISH_SCAL_FACT`). When `treat_expansion=True`,
expands `everywhere[i, j]` using a front-propagation formula driven by `migrate[j]`, `dt`,
and the 4 cardinal-direction entries of `neighbours` (indices 0, 2, 4, 6 of the 8-neighbour
table; fixed-direction stencil). The `need_adjacent` flag selects between boundary-only and
interior-plus-boundary expansion. The per-PFT individual increment `d_ind` is then set from
establishment rate, `everywhere`, and `avail_tree` (trees) or `npp_longterm`-weighted
grass-competition terms.

**§3 — Static branch** (`:671-733`, active when `ok_dgvm=False`).  
Computes FPC for natural trees and grasses from `cn_ind × ind × (1 − exp(−k × LAI_ind))`,
where `LAI_ind = sla[j] × lm_lastyearmax / (ind × cn_ind)`. Sets `d_ind` from
`ESTAB_MAX_TREE × gap_factor × dt / ONE_YEAR` for trees (capped at `ind ≤ 2`), or
`(1 − fpc_nat) × dt / ONE_YEAR` for grasses. In both cases, if `ind == 0` and the PFT has
cover, `d_ind` is set to `IND_0_ESTAB` (bootstrapping seedling establishment from zero).

**§4 — Biomass and age accounting** (`:737-987`, always executed for natural PFTs).  
For each natural PFT `j` and each biomass compartment `k ∈ {0..7}`:

- If `ok_herbivores`, `d_ind` is first down-weighted by `exp(−tau_eatup / herbivores[:, j])`.
- Two branches handle sapling insertion: **first-ever establishment** (`total_bm_c ≤ MIN_STOMATE`)
  adds `d_ind × bm_sapl[j, k] / veget_cov_max` directly; **existing-population establishment**
  (`total_bm_c > MIN_STOMATE`) distributes sapling biomass proportionally to the existing
  biomass profile. In both branches a **crowding correction** applies when the local tree
  fraction is large (`veget_cov_max_tree > 0.1` and the PFT's share is below the per-tree
  mean): excess biomass over `npp_longterm / ONE_YEAR` is rerouted to `bm_to_litter` and
  `co2_to_bm`.
- `woodmass_ind` is updated for tree PFTs by area-weighted averaging of existing and sapling
  wood masses.
- `leaf_age[:, j, 0]` is diluted by the incoming young-leaf mass.
- `leaf_frac` is renormalised across age classes. A numerical-conditioning gate
  (`biomass[ileaf] > 2 × MIN_STOMATE`, widened from the Fortran `> MIN_STOMATE`) prevents
  near-zero denominators from producing meaningless fractions when the leaf pool is clamped
  at the floor after first establishment. This change is applied symmetrically to the Fortran
  reference and the chain.
- `age[:, j]` is diluted: `age × ind / (ind + d_ind)`.
- `ind[:, j]` is incremented by `d_ind`.

---

## Jitted entry point

```python
JITTED_OP = jax.jit(
    establish,
    static_argnames=("probe_id", "ok_dgvm_i", "treat_expansion_i", "ok_herbivores_i"),
)
```

The function signature is:

```python
def establish(
    inputs: Inputs,
    *,
    probe_id: str = "",
    ok_dgvm_i: int = 0,
    treat_expansion_i: int = 0,
    ok_herbivores_i: int = 0,
) -> Outputs:
```

`probe_id` is a trace-only token (consumed as `del probe_id`; never enters the numerical
body). The three integer flags are cast to `bool` inside the body; each one genuinely changes
the computation graph, so all four are declared `static_argnames`.

### Mode flags

| flag | type | default | gates |
|:--|:--|:--|:--|
| `ok_dgvm_i` | `int` (→ `bool`) | `0` | §2 vs §3 branch; DGVM-style FPC+everywhere vs static LPJ-style FPC |
| `treat_expansion_i` | `int` (→ `bool`) | `0` | within §2 only: cardinal-direction front propagation updating `everywhere` |
| `ok_herbivores_i` | `int` (→ `bool`) | `0` | §4: applies `exp(−tau_eatup / herbivores)` attenuation to `d_ind` before biomass insertion |

---

## Inputs

All fields are `jax.Array` (float64 unless noted). INTENT `in` fields are read but not
modified; INTENT `inout` fields are mutated and re-emitted in `Outputs`.

| field | shape | dtype | intent | meaning |
|:--|:--|:--|:--|:--|
| `dt` | `()` scalar | float64 | in | time step, days |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT-presence mask |
| `regenerate` | `(npts, nvm)` | float64 | in | regeneration score; PFT eligible only if `> REGENERATE_CRIT` |
| `neighbours` | `(npts, NbNeighb)` | int32 | in | 1-based indices of the 8 neighbours (NbNeighb=8 pinned); directions 0,2,4,6 used for N/S/E/W front propagation |
| `resolution` | `(npts, 2)` | float64 | in | grid-cell side lengths (m), `[dx, dy]` |
| `need_adjacent` | `(npts, nvm)` | bool | in | if True, use boundary-only expansion for `everywhere`; if False, add interior-area contribution |
| `herbivores` | `(npts, nvm)` | float64 | in | herbivore pressure (units: days); used as `tau_eatup / herbivores` exponent |
| `precip_annual` | `(npts,)` | float64 | in | annual precipitation (mm/yr); climate gate: `≥ PRECIP_CRIT` |
| `gdd0` | `(npts,)` | float64 | in | growing-degree days above 0 °C; climate gate: `≥ GDD_CRIT_ESTAB` |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | in | last-year maximum leaf mass (gC m⁻²) |
| `cn_ind` | `(npts, nvm)` | float64 | in | crown area per individual (m²) |
| `lai` | `(npts, nvm)` | float64 | in | current LAI; value `VAL_EXP=999999` signals "evergreen sentinel" — skips the Beer-law FPC term |
| `avail_tree` | `(npts,)` | float64 | in | available space fraction for tree establishment |
| `npp_longterm` | `(npts, nvm)` | float64 | in | long-term mean NPP (gC m⁻² d⁻¹); used in grass competition weight and crowding cap |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | maximum vegetation cover fraction per PFT |
| `mortality` | `(npts, nvm)` | float64 | in | per-PFT mortality rate (yr⁻¹); used in crowding-correction litter flux |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | inout | leaf age per age class (days) |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | fraction of leaf mass in each age class |
| `ind` | `(npts, nvm)` | float64 | inout | individual density (individuals m⁻²) |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | biomass by pool and element (gC m⁻²) |
| `age` | `(npts, nvm)` | float64 | inout | mean stand age (years) |
| `everywhere` | `(npts, nvm)` | float64 | inout | reachability fraction [0, 1] — fraction of grid cell accessible by dispersal |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO₂ flux converted to biomass (gC m⁻² d⁻¹) |
| `woodmass_ind` | `(npts, nvm)` | float64 | inout | total wood mass per individual (gC) |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | biomass flux to litter (gC m⁻² d⁻¹) |

---

## Output ports

`OUTPUT_PORTS = ("ind", "everywhere", "co2_to_bm", "woodmass_ind", "age", "leaf_age", "leaf_frac", "biomass", "bm_to_litter")`

These are the 9 INTENT(inout) fields re-emitted by the `Outputs` dataclass.

| port | shape | meaning |
|:--|:--|:--|
| `ind` | `(npts, nvm)` | updated individual density |
| `everywhere` | `(npts, nvm)` | updated reachability fraction |
| `co2_to_bm` | `(npts, nvm)` | updated CO₂-to-biomass flux |
| `woodmass_ind` | `(npts, nvm)` | updated wood mass per individual |
| `age` | `(npts, nvm)` | diluted mean stand age |
| `leaf_age` | `(npts, nvm, nleafages)` | diluted leaf age per age class |
| `leaf_frac` | `(npts, nvm, nleafages)` | renormalised leaf age-class fractions |
| `biomass` | `(npts, nvm, nparts, nelements)` | updated biomass pools |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | updated litter flux |

---

## Key closure constants

All values are sourced from `orchidee_dgvm.pft.establish` and `orchidee_dgvm.pft.pft_tables`,
which cite `constantes_var.f90` and `stomate_data.f90` at the monorepo commit above.

### Numerical / physical

| name | value | meaning |
|:--|:--|:--|
| `MIN_STOMATE` | `1e-8` | floor guard for near-zero quantities |
| `VAL_EXP` | `999999.0` | sentinel: LAI field = "evergreen, skip Beer-law term" |
| `MIN_COVER` | `0.05` | minimum FPC value used as `max(…, MIN_COVER)` in Beer-law |
| `ONE_YEAR` | `365.0` | days per year (used to convert `dt`-based rates to yr⁻¹) |

### Establishment

| name | value | meaning |
|:--|:--|:--|
| `ESTAB_MAX_TREE` | `0.12` | maximum tree establishment rate (yr⁻¹) |
| `ESTAB_MAX_GRASS` | `0.12` | maximum grass establishment rate (yr⁻¹) |
| `ESTABLISH_SCAL_FACT` | `5.0` | scaling exponent in `(1−exp(−5×gap)) × gap` establishment formula |
| `MAX_TREE_COVERAGE` | `0.98` | ceiling on total FPC for grass establishment rate |
| `IND_0_ESTAB` | `0.2` | bootstrap individual density when `ind == 0` |
| `PRECIP_CRIT` | `100.0` | minimum annual precipitation (mm yr⁻¹) for climate gate |
| `GDD_CRIT_ESTAB` | `150.0` | minimum GDD₀ for climate gate |
| `REGENERATE_CRIT` | `1/e ≈ 0.368` | minimum regeneration score for PFT to receive new individuals |
| `MIGRATE_TREE` | `10000.0` | tree dispersal speed (m yr⁻¹); used in front-propagation |
| `MIGRATE_GRASS` | `10000.0` | grass dispersal speed (m yr⁻¹) |

### Pipe-model (sapling derivation)

| name | value | meaning |
|:--|:--|:--|
| `PIPE_TUNE1` | `100.0` | pipe-model leaf-to-stem area constant |
| `PIPE_TUNE2` | `40.0` | pipe-model height constant |
| `PIPE_TUNE3` | `0.5` | height–diameter exponent |
| `PIPE_TUNE4` | `0.3` | maximum-diameter scaling |
| `PIPE_DENSITY` | `2.0e5` | wood density (g m⁻³) |
| `PIPE_K1` | `8.0e3` | leaf-area to sapwood-area constant |

---

## Shape-axis encoding

| axis | size | how resolved |
|:--|:--|:--|
| `npts` | runtime-generic | read from `inputs.PFTpresent.shape[0]` at trace time |
| `nvm` | 13 (pinned) | `Closures.NVM = pft_tables.NVM` |
| `NbNeighb` | 8 (pinned) | source aborts if ≠ 8; direction indices `{0,2,4,6}` are fixed for N/S/E/W |
| `nleafages` | 4 (pinned) | `Closures.NLEAFAGES = pft_tables.NLEAFAGES` |
| `nparts` | 8 (pinned) | `Closures.NPARTS = pft_tables.NPARTS` |
| `nelements` | 1 (pinned) | `Closures.NELEMENTS = pft_tables.NELEMENTS`; carbon-only slice |

The operator operates on the carbon element slice `biomass[:,:,:,ICARBON]` (where `ICARBON=0`)
internally, then re-stacks into the full `(npts, nvm, nparts, nelements)` port before returning.

---

## Scope caveats

The current doc describes the JAX kernel only. The `Inputs` dataclass defines the exact
port surface; fields that appear in the Fortran argument list but are absent from `Inputs`
(e.g. `senescence`, `cn_ind` update, `PFTpresent` mutation) are not written by this kernel.
