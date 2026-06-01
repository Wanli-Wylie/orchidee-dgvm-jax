> **English** · [中文](../operators-zh/fire.md)

# fire — compute fire-driven biomass loss and CO2 emission

`fire` is a per-cell tendency operator in the ORCHIDEE STOMATE DGVM
(`lpj_fire.f90`). It sits at the head of the vegetation-dynamics sequence
(fire → kill → gap → light → establish → crown → cover) and quantifies how
much standing biomass and litter is consumed by fire each time step, routing
the consumed mass to a CO2 flux and adjusting the INTENT(inout) pools in place.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_fire.py`.

Fortran source-of-record: `SUBROUTINE fire` @ `src_stomate/lpj_fire.f90:120–519`,
commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

---

## What it computes

The operator proceeds in five numbered sections that mirror the Fortran source.

**§1 — Initialise output.**
`co2_fire` is zeroed to `(npts, nvm)` float64; all other outputs are carried
forward from the inout inputs before being updated.

**§2 — Fire probability (`lpj_fire.f90:257–299`).**
Above-ground metabolic and structural litter are summed per PFT to give
`litter_above`. A moisture limit (`moistlimit`) is constructed as the
PFT-flammability-weighted (`flam`) fraction of above-ground litter, conditional
on temperature above 0 °C and non-trivial litter. The dimensionless fire index
for the current day is

```
fireindex_daily = exp(−π · (litterhum_daily / moistlimit)²)
```

when `moistlimit > MIN_STOMATE`, else zero. Both `fireindex` and `firelitter`
are then updated as exponential moving averages with a 30-day time constant
(`TAU_FIRE = 30.0`):

```
fireindex = ((TAU_FIRE − dt)·fireindex + dt·fireindex_daily) / TAU_FIRE
firelitter = ((TAU_FIRE − dt)·firelitter + dt·litter_above) / TAU_FIRE
```

PFT 0 (bare soil sentinel) is excluded from all updates via `pft_active = arange(nvm) >= 1`.

**§3 — Fire fraction (`lpj_fire.f90:301–335`).**
The annual fire fraction `aff` is computed from `fireindex` via the helper
`_firefrac_func` (Thonicke et al. 2001, eq. 9; coefficients from
`constantes_var.f90:721`). The per-timestep fraction `firefrac` is:

- exact power law: `1 − (1−aff)^(dt/ONE_YEAR)` when `aff > 0.1`
- linear approximation: `aff·dt/ONE_YEAR` otherwise

`firefrac` is zeroed for non-natural PFTs and for PFTs whose long-term fire
litter (`firelitter`) is below `LITTER_CRIT = 200.0 g C m⁻²`. A floor of
`0.001·dt/ONE_YEAR` is applied for natural PFTs before the `disable_fire`
gate (§4 dispatch) forces `firefrac` to zero if `disable_fire_i ≠ 0`.

**§4 — Fire impact on biomass and plant density (`lpj_fire.f90:337–423`).**
Per-PFT fire disturbance is `(1 − resist) · firefrac`. For grasses, roots
(`IROOT`) and carbon reserves (`ICARBRES`) are excluded from burning.
Consumed biomass contributes to `co2_fire` at rate `co2frac[part]/dt`;
the non-emitted residue is added to `bm_to_litter` (carbon element only).
Remaining biomass is reduced by `(1 − fire_disturb)`.

Tree individual density `ind` is reduced by the same factor when either
`ok_dgvm_i ≠ 0` or `lpj_gap_const_mort_i == 0` (the density gate).

**§5 — Burn litter (`lpj_fire.f90:425–502`).**
Metabolic above-ground litter is multiplied by `(1 − firefrac)` and its
carbon contributes directly to `co2_fire`. Structural litter combustion
respects a lignin-dependent residual fraction `FIRE_RESIST_STRUCT · lignin_struc[:,:,IABOVE]`;
the non-combusted structural residue is retained in the structural pool.
`dead_leaves` is reduced by `(1 − firefrac)`.

When `spinup_analytic_i ≠ 0`, the `MatrixA` spin-up matrix diagonal and
sub-diagonal entries for the above-ground structural and metabolic pools
are decremented by `firefrac` (net of the structural residual) via
`lax.cond(_spinup_update, ...)`.

---

## JIT entry point

```python
JITTED_OP = jax.jit(
    fire,
    static_argnames=(
        "probe_id",
        "disable_fire_i",
        "spinup_analytic_i",
        "ok_dgvm_i",
        "lpj_gap_const_mort_i",
    ),
)
```

`probe_id` is a trace label only; the four integer flags genuinely change
graph structure (Python `if` / `lax.cond`) and must be static.

| flag | type | what it gates |
|:--|:--|:--|
| `disable_fire_i` | `int` | `lax.cond`: zeros all of `firefrac` when non-zero (§3 gate) |
| `spinup_analytic_i` | `int` | `lax.cond`: applies `_spinup_update` to `MatrixA` when non-zero (§5) |
| `ok_dgvm_i` | `int` | Python `|`: enables tree-density (`ind`) reduction when non-zero, combined with `lpj_gap_const_mort_i` (§4) |
| `lpj_gap_const_mort_i` | `int` | Python `|`: tree-density reduction also active when this is zero (§4) |

Mode combinations:

| `ok_dgvm` | `disable_fire` | `spinup_analytic` | `lpj_gap_const_mort` | behaviour |
|:-:|:-:|:-:|:-:|:--|
| 1 | 0 | 0 | 0 | DGVM dynamic — real fire-fraction and fire-death branches active |
| 1 | 1 | 0 | 0 | `disable_fire` ON — fire fraction forced to zero (source default) |
| 1 | 0 | 1 | 0 | `spinup_analytic` ON — MatrixA analytic spin-up branch active |
| 0 | 0 | 0 | 1 | `ok_dgvm` OFF + `lpj_gap_const_mort` ON — no dynamic tree-density gate |

---

## Inputs

All array leaves are `jnp.float64`. `_in` suffix marks INTENT(inout) fields
(the un-suffixed name reappears on Outputs after update).

| field | shape | intent | description |
|:--|:--|:--|:--|
| `dt` | scalar | in | timestep length (days) |
| `litterpart` | `(npts, nvm, nlitt)` | in | metabolic/structural litter fraction per PFT |
| `litterhum_daily` | `(npts,)` | in | daily litter humidity index |
| `t2m_daily` | `(npts,)` | in | daily 2-m air temperature (K) |
| `lignin_struc` | `(npts, nvm, nlevs)` | in | structural litter lignin fraction per level |
| `fireindex_in` | `(npts, nvm)` | inout | long-term fire index (exponential moving average) |
| `firelitter_in` | `(npts, nvm)` | inout | long-term fire litter (g C m⁻², EMA) |
| `biomass_in` | `(npts, nvm, nparts, nelements)` | inout | biomass per PFT, compartment, element |
| `ind_in` | `(npts, nvm)` | inout | individual plant density (ind m⁻²) |
| `litter_in` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | litter pools |
| `dead_leaves_in` | `(npts, nvm, nlevs)` | inout | dead-leaf pool per level |
| `bm_to_litter_in` | `(npts, nvm, nparts, nelements)` | inout | biomass-to-litter transfer accumulator |
| `MatrixA_in` | `(npts, nvm, nbpools, nbpools)` | inout | analytic spin-up transfer matrix |

Note: `veget_cov_max` (`lpj_fire.f90:146`) is body-inactive and dropped from the
input surface.

---

## Outputs

`OUTPUT_PORTS = ("co2_fire", "fireindex", "firelitter", "biomass", "ind", "litter", "dead_leaves", "bm_to_litter", "MatrixA")`

| port | shape | intent | description |
|:--|:--|:--|:--|
| `co2_fire` | `(npts, nvm)` | out | fire CO2 flux (g C m⁻² d⁻¹) |
| `fireindex` | `(npts, nvm)` | inout | updated long-term fire index |
| `firelitter` | `(npts, nvm)` | inout | updated long-term fire litter (g C m⁻²) |
| `biomass` | `(npts, nvm, nparts, nelements)` | inout | biomass reduced by fire disturbance |
| `ind` | `(npts, nvm)` | inout | individual density reduced for trees (mode-gated) |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | litter pools post-combustion |
| `dead_leaves` | `(npts, nvm, nlevs)` | inout | dead-leaf pool reduced by fire |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | inout | updated biomass-to-litter transfer |
| `MatrixA` | `(npts, nvm, nbpools, nbpools)` | inout | spin-up matrix updated (spinup_analytic gate) |

---

## Key closure constants

All values lifted from ORCHIDEE source-of-record at the pinned commit.

| name | value | source | meaning |
|:--|:--|:--|:--|
| `NVM` | `13` | `pft_parameters_var.f90:37` | number of PFTs (pinned shape axis) |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | near-zero sentinel for safe division |
| `PI` | `3.14159265…` | `constantes_var.f90:216` | π used in Gaussian fireindex formula |
| `ZERO_CELSIUS` | `273.15` | `constantes_var.f90:236` | 0 °C in K; temperature gate for fire |
| `TAU_FIRE` | `30.0` | `constantes_var.f90:703` | EMA time constant for fireindex/firelitter (days) |
| `LITTER_CRIT` | `200.0` | `constantes_var.f90:705` | minimum fire litter to allow fire (g C m⁻²) |
| `FIRE_RESIST_STRUCT` | `0.5` | `constantes_var.f90:709` | fraction of structural litter combustion resisted by lignin |
| `ONE_YEAR` | `365.0` | `time.f90:77` | days per year |
| `FLAM` | `(−9999, 0.15, 0.25, …, 0.35)` | `constantes_mtc.f90:474–476` | PFT-specific flammability factor |
| `RESIST` | `(−9999, 0.95, 0.90, …, 0.0)` | `constantes_mtc.f90:478–480` | PFT fire resistance (source-of-record table) |
| `CO2FRAC` | `(0.95, 0.95, 0.0, 0.3, 0.0, 0.0, 0.95, 0.95)` | `constantes_var.f90:713–714` | fraction of each biomass compartment emitted as CO2 |
| `FIREFRAC_COEFF` | `(0.45, 0.8, 0.6, 0.13)` | `constantes_var.f90:721` | Thonicke (2001) eq. 9 polynomial coefficients |

`RESIST` uses the **source-of-record** table; the non-source legacy table
`(0, .95, .90, .12, …)` seen in some ORCHIDEE deployments is not used here.

---

## Shape-axis encoding

| axis | size | treatment |
|:--|:--|:--|
| `npts` | runtime | read from `.shape[0]` at trace time — runtime-generic |
| `nvm` | 13 | pinned at `Closures.NVM = 13`; PFT 0 is the bare-soil sentinel, active PFTs are `j ∈ [1, 12]` |
| `nlitt` | 2 | preserved-as-source (`IMETABOLIC=0`, `ISTRUCTURAL=1`) |
| `nlevs` | 2 | preserved-as-source (`IABOVE=0`, `IBELOW=1`) |
| `nparts` | 8 | preserved-as-source; compartment indices 0-based |
| `nelements` | 1 | preserved-as-source (`ICARBON=0`) |
| `nbpools` | 7 | preserved-as-source (`ISTRUCTURAL_ABOVE=0`, `IMETABOLIC_ABOVE=2`) |

---

## Pattern composition

`D2 ∘ D1 ∘ A5 ∘ F1` (from the module docstring):

- **D2** — scalar mode-flag dispatch (`disable_fire`, `spinup_analytic`,
  `ok_dgvm`, `lpj_gap_const_mort`) via static kwargs, Python `if`, and `lax.cond`.
- **D1** — per-PFT / per-cell predicates (`natural`, `is_tree`, mask divides).
- **A5** — per-PFT columnwise arithmetic, broadcast over the `nvm` axis
  (source `DO j=2,nvm` has no cross-PFT dependency).
- **F1** — per-part reduction (`co2_fire` sum over the `nparts` axis).
