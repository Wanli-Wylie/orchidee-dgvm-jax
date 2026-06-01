> **English** · [中文](../operators-zh/phenology.md)

# phenology — leaf-onset and senescence scheduling

`phenology` determines when each PFT initiates leaf growth (`begin_leaves`) and
drives the seasonal transitions of `leaf_frac`, `leaf_age`, `biomass`, and
`co2_to_bm`. It dispatches to one of six per-PFT onset models based on the
compile-time table `Closures.PHENO_MODEL`, and produces the boolean onset signal
`begin_leaves` as its sole INTENT(out) port. It is a STOMATE operator in the
DGVM sequence.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_phenology.py`.

Fortran source-of-record: `SUBROUTINE phenology` @
`src_stomate/stomate_phenology.f90:169-558` plus six per-branch onset helpers
(`pheno_hum`, `pheno_moi`, `pheno_humgdd`, `pheno_moigdd`, `pheno_ncdgdd`,
`pheno_ngd`) @ ORCHIDEE monorepo `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

## Algorithm summary

The operator executes four sequential phases.

**§2.1 — allow\_initpheno gate.** A boolean mask `allow_initpheno(npts, nvm)` is
derived from `when_growthinit > MIN_GROWTHINIT_TIME` (300 days). PFT-0 column is
forced to `False` unconditionally.

**§2.2 — when\_growthinit advance.** Every cell increments
`when_growthinit[:, :] += dt` regardless of onset.

**§3 — Leaf onset per PFT.** The driver loops over PFTs 1–12. For each PFT the
onset model is looked up from `Closures.PHENO_MODEL` (a compile-time 13-element
tuple). A Python `if/elif` selects one of six onset helpers at trace time,
producing a boolean column `begin_j(npts,)`. The six models are:

| Model | Helper | Key conditions |
|-------|--------|----------------|
| `"moi"` | `_pheno_moi` | `moiavail_week > moiavail_month` and `time_hum_min > HUM_MIN_TIME`, or `moiavail_month >= moiavail_always` |
| `"hum"` | `_pheno_hum` | `moiavail_week >= availability_crit` and `moiavail_month < moiavail_week`, or `moiavail_month >= moiavail_always` |
| `"humgdd"` | `_pheno_humgdd` | GDD ≥ quadratic threshold (long-term T), temperature warming, and moisture rise |
| `"moigdd"` | `_pheno_moigdd` | GDD ≥ quadratic threshold, temperature warming, moisture rise, optional `PHENO_MOIGDD_T_CRIT` floor |
| `"ncdgdd"` | `_pheno_ncdgdd` | `gdd_midwinter >= gdd_min(ncd)` where `gdd_min = GDDNCD_REF / exp(GDDNCD_CURVE * ncd) − GDDNCD_OFFSET`; resets `gdd_midwinter` to UNDEF on onset |
| `"ngd"` | `_pheno_ngd` | `ngd_minus5 >= NGD_CRIT` and weekly T > monthly T |
| `"none"` | — | `begin_j = False` (evergreens; no onset check) |

All helpers gate their result with `PFTpresent[:, j] & allow_initpheno[:, j]`.
The `_pheno_ncdgdd` helper also returns an updated `gdd_midwinter` column
(reset to UNDEF on onset), which is threaded through the working array.
Final `begin_leaves(npts, nvm)` is assembled by `jnp.stack`.

**§4-preamble — LastTsYear evergreen-recovery block** *(guarded by
`last_ts_year_int`).* Executed only when `last_ts_year_int != 0`. For every PFT
with `ALWAYS_INIT[j] == True` and `PHENO_MODEL[j] == "none"`, cells where
`veget_cov_max > MIN_SECHIBA` and `leaf_bm < MIN_SECHIBA` receive a biomass
injection: `lm_min = LAI_INITMIN[j] / SLA[j]` is added to both leaf and root
carbon pools, and `co2_to_bm` is incremented by `2 * lm_min / dt`.

**§4 — Leaf growth and biomass allocation on onset.** For each PFT where
`begin_j` is True and `leaf_bm < lm_min`: reserves carbon (`ICARBRES`) are
drawn (up to `2 * lm_min`); if `ALWAYS_INIT[j]` and reserves are insufficient,
the shortfall is charged to `co2_to_bm`; leaf and root biomass each receive half
the drawn carbon. `when_growthinit` is reset to 0 at onset. `leaf_frac[:, j, 0]`
is set to 1.0 and all other age classes to 0.0; `leaf_age` is zeroed across all
age classes.

## Pattern composition

```
phenology = D3 ∘ D1 ∘ A5
```

- **D3** — per-PFT `SELECT CASE (pheno_model(j))` is a 7-way enum dispatch.
  `PHENO_MODEL` is a Closures-pinned compile-time table; the per-PFT loop is
  statically unrolled and each onset helper is selected at trace time.
- **D1** — per-cell field-valued predicates (`PFTpresent`, `allow_initpheno`,
  `begin_leaves`, biomass thresholds) realised as `jnp.where` masked updates
  over the `npts` axis.
- **A5** — pointwise per-cell arithmetic broadcast over the cell axis.
- The §4-preamble LastTsYear block adds a **D2** scalar whole-block gate over the
  same D1/A5 structure.

## Shape-axis encoding

| Axis | Kind | Value |
|------|------|-------|
| `npts` | runtime-generic | read from `.shape[0]` at trace time |
| `nvm` | pinned | `Closures.NVM = 13` |
| `nleafages` | pinned | `Closures.NLEAFAGES = 4` |
| `nparts` | pinned | `Closures.NPARTS = 8` |
| `nelements` | pinned | `Closures.NELEMENTS = 1` |

## JIT entry point

```python
JITTED_OP = jax.jit(
    phenology,
    static_argnames=("probe_id", "last_ts_year_int"),
)
```

`static_argnames` covers two trace-level keywords:

| Keyword | Type | What it gates |
|---------|------|---------------|
| `last_ts_year_int` | `int` (0 or non-zero) | The §4-preamble LastTsYear evergreen-recovery block (`stomate_phenology.f90:435-447`). A Python `if` makes this a graph-structure change → must be static; one JIT trace per value. |
| `probe_id` | any (trace label) | No computation; consumed by `params.get("probe_id")` for trace identification only. |

## Inputs

| Field | Shape | dtype | Intent | Description |
|-------|-------|-------|--------|-------------|
| `dt` | `()` | float64 | in | Timestep length (days) |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT presence mask |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | Maximum fractional vegetation cover |
| `t2m_longterm` | `(npts,)` | float64 | in | Long-term 2-m air temperature (K) |
| `t2m_month` | `(npts,)` | float64 | in | Monthly mean 2-m air temperature (K) |
| `t2m_week` | `(npts,)` | float64 | in | Weekly mean 2-m air temperature (K) |
| `maxmoiavail_lastyear` | `(npts, nvm)` | float64 | in | Maximum moisture availability last year |
| `minmoiavail_lastyear` | `(npts, nvm)` | float64 | in | Minimum moisture availability last year |
| `moiavail_month` | `(npts, nvm)` | float64 | in | Monthly mean moisture availability |
| `moiavail_week` | `(npts, nvm)` | float64 | in | Weekly mean moisture availability |
| `gdd_m5_dormance` | `(npts, nvm)` | float64 | in | GDD since −5 °C dormancy threshold |
| `gdd_midwinter` | `(npts, nvm)` | float64 | **inout** | Midwinter GDD accumulator (reset to UNDEF on `ncdgdd` onset) |
| `ncd_dormance` | `(npts, nvm)` | float64 | in | Number of chilling days during dormancy |
| `ngd_minus5` | `(npts, nvm)` | float64 | in | Number of growing days above −5 °C |
| `time_hum_min` | `(npts, nvm)` | float64 | in | Time since minimum moisture availability |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | **inout** | PFT biomass by part and element |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | **inout** | Fraction of leaves in each age class |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | **inout** | Age of leaves in each age class |
| `when_growthinit` | `(npts, nvm)` | float64 | **inout** | Time since last growth initiation (days; incremented each step, reset to 0 on onset) |
| `co2_to_bm` | `(npts, nvm)` | float64 | **inout** | CO2 flux to biomass (gC m−2 day−1) |

> `gpp` and `senescence` are declared as body-inactive INTENT(in) source ports
> and are **dropped** from `Inputs` (not read by the body).

## Output ports

`OUTPUT_PORTS` lists all fields the operator writes back to shared state:

| Port | Shape | dtype | INTENT | Description |
|------|-------|-------|--------|-------------|
| `gdd_midwinter` | `(npts, nvm)` | float64 | inout | Reset to UNDEF on `ncdgdd` onset |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | Leaf/root/reserve carbon updated on onset |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | Age-class fractions reset to `[1,0,0,0]` on onset |
| `leaf_age` | `(npts, nvm, nleafages)` | float64 | inout | Age-class values zeroed on onset |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | Incremented every step; reset to 0 on onset |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO2 deficit charged when reserves are insufficient |
| `begin_leaves` | `(npts, nvm)` | bool | **out** | Leaf-onset signal for the current timestep |

## Key Closures constants

| Name | Value | Meaning |
|------|-------|---------|
| `MIN_GROWTHINIT_TIME` | 300.0 | Minimum days since growth init before re-onset is allowed |
| `MOIAVAIL_ALWAYS_TREE` | 1.0 | Moisture availability threshold above which trees always onset |
| `MOIAVAIL_ALWAYS_GRASS` | 0.6 | Same threshold for grasses |
| `T_ALWAYS_ADD` | 10.0 | Offset added to ZERO_CELSIUS (273.15) for the `t_always` temperature gate |
| `GDDNCD_REF` | 603.0 | Reference GDD used in `ncdgdd` onset curve |
| `GDDNCD_CURVE` | 0.0091 | Exponential decay coefficient in `ncdgdd` onset curve |
| `GDDNCD_OFFSET` | 64.0 | Offset subtracted from `ncdgdd` onset curve |
| `UNDEF` | −9999.0 | Sentinel for uninitialised/invalid fields |
| `MIN_SECHIBA` | 1.0e-8 | Near-zero guard for vegetation cover and biomass checks |
| `ZERO_CELSIUS` | 273.15 | Kelvin offset for temperature conversions |

PFT-indexed closures (`PHENO_MODEL`, `IS_TREE`, `SLA`, `LAI_INITMIN`,
`ALWAYS_INIT`, `HUM_FRAC`, `HUM_MIN_TIME`, `PHENO_GDD_CRIT_C/B/A`,
`PHENO_MOIGDD_T_CRIT`, `NGD_CRIT`, `NCDGDD_TEMP`) are 13-element tuples baked
at import time from `constantes_mtc.f90` / `stomate_data.f90`.

## Notes

**`last_ts_year_int` mode flag.** The sole behavioural mode flag. When non-zero
(final timestep of the calendar year), the §4-preamble evergreen-recovery block
injects `lm_min = LAI_INITMIN[j] / SLA[j]` into leaf and root carbon for
evergreen PFTs (`PHENO_MODEL == "none"` and `ALWAYS_INIT == True`) where cover
is present but leaf biomass has collapsed. The Python `if last_ts_year:` makes
this a graph-structure change, requiring a separate JIT trace.

**`begin_leaves` type.** The Fortran source carries `begin_leaves` as LOGICAL;
the JAX kernel emits it as `bool` (`jnp.stack` of boolean columns). The
shared-state surface may carry it as `float64` (0.0/1.0) for numerical
consistency across the chain.

**`ncdgdd` inout coupling.** `gdd_midwinter` is both read and written inside the
onset loop: `_pheno_ncdgdd` resets the column to UNDEF on onset, threading the
updated array back via the working copy before the final `Outputs` is assembled.

**Chain status.** `phenology` is present in the library but not currently wired
into the active chain.
