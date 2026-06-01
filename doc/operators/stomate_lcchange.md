> **English** · [中文](../operators-zh/stomate_lcchange.md)

# stomate_lcchange — land-cover-change carbon flux redistribution

`stomate_lcchange` (STOMATE `stomate_lcchange.f90`, subroutine `lcchange_main`,
lines 76–376 @ commit `79e97066`) computes the carbon fluxes that arise when
fractional PFT cover changes between time steps. When a PFT loses cover, its
biomass and litter pools are proportionally reduced and the displaced carbon is
partitioned into an immediate atmosphere flux and into decadal/centennial product
pools. When a PFT gains cover, new establishment biomass is added. The operator
is the STOMATE accounting layer for land-use and land-cover change (LULCC).

The operator is present in the library (implemented at
`src/orchidee_dgvm/operators/orchidee_stomate_lcchange.py`) but is not wired
into the current simulation chain.

---

## Algorithm

The body maps one-to-one to `lcchange_main`. Four logical stages:

### 1. Initialisation (source lines :175–185)

The six INTENT(out) scalars/arrays are zeroed. `prod10[:,0]` and `prod100[:,0]`
are also zeroed (the product-pool input slot is cleared before accumulation).

### 2. Cover-change vector and donor-weighted dilution (:194–208)

```
delta_veg = veget_cov_max_new - veget_cov_max_old          # (npts, nvm)
delta_veg_sum = SUM(delta_veg, MASK=delta_veg < 0.)        # (npts, 1)
```

For each PFT `j` with `delta_veg(j) < -min_stomate` (decreasing, `j >= 2`),
a weight `w(i,j) = delta_veg(i,j) / delta_veg_sum(i)` is formed. These weights
drive three donor-reduction quantities used later in the increase branch:

- `dilu_lit(npts, nlitt, nlevs, nelements)` — weighted litter donated from
  shrinking PFTs.
- `dilu_soil_carbon(npts, ncarb)` — weighted soil carbon donated.
- `biomass_loss(npts, nparts, nelements)` — weighted biomass donated.

### 3. Per-PFT update (static unroll over `j = 1..NVM-1`)

The Fortran `DO j=2,nvm` is statically unrolled (Pattern A5) over
`Closures.NVM = 13`. PFT slot 0 (Fortran index 1, bare soil) is never touched.

**Increase arm** (`delta_veg(j) > min_stomate`):

- *New establishment sub-arm* (`veget_cov_max_old < min_stomate`): sets
  `cn_ind` from `CN_SAPL[j]` (trees) or `1.0` (grasses), sets `ind =
  delta_veg / cn_ind`, marks `PFTpresent = True`, `senescence = False`,
  `everywhere = 1.0`, `age = 0`, `when_growthinit = LARGE_VALUE`,
  `npp_longterm = NPP_LONGTERM_INIT`, `leaf_frac[:,j,0] = 1.0`, and
  `lm_lastyearmax = bm_sapl[j,ileaf,icarbon] * ind`.
- Biomass is updated as a cover-weighted average of old biomass and new sapling
  biomass, capped so `bm_new / delta_veg` does not exceed the current
  per-cell biomass density.
- `co2_to_bm` is incremented by the carbon fraction of the new biomass
  scaled by `dt_days / (ONE_YEAR * veget_cov_max_new)`.
- Litter and soil carbon at PFT `j` are diluted with the donor-PFT weighted
  averages.
- `bm_to_litter` at PFT `j` receives contributions from `biomass_loss` for
  six biomass components (all except `isapabove`). **Note:** the source
  Fortran formula applies the `/ new` divisor only to the donor term, not
  to the existing `bm_to_litter * old` term — the JAX body preserves this
  operator-precedence faithfully.
- `age` is rescaled: `age * veget_cov_max_old / veget_cov_max_new`.

**Else arm** (`delta_veg(j) <= min_stomate`, i.e. no increase):

- `above = biomass(j, isapabove, icarbon) + biomass(j, iheartabove, icarbon)`.
- `convflux`, `convfluxpft`, `prod10[:,0]`, `prod100[:,0]` each accumulate a
  term proportional to `above * delta_veg` weighted by the PFT-specific
  coefficients `COEFF_LCCHANGE_1/10/100[j]` (from `constantes_mtc.f90`).
- `fDeforestToProduct(j) = -above * delta_veg`.
- `fLulccResidue(j) = -(sum of 6 below-ground biomass components) * delta_veg`.
- *Total-reduction sub-arm* (`veget_cov_max_new < min_stomate`): resets `ind`,
  `biomass`, `age`, `PFTpresent`, `senescence`, `when_growthinit`,
  `everywhere`, `carbon`, `litter`, `bm_to_litter`, and `turnover_daily` all
  to zero/False/UNDEF for PFT `j`.

### 4. Product-pool conveyors (B5 fixed-shift) (:333–360)

**Decade conveyor** (`flux10` / `prod10`):

```
cflux_prod10 += SUM(flux10[:,1:10], axis=1)            # accumulate ages 2–10
prod10[:,2:11] = clip_to_zero(prod10[:,1:10] - flux10[:,0:9])
flux10[:,1:10] = flux10[:,0:9]                         # right-shift
cflux_prod10 += flux10[:,0]                            # original age-1 slot
flux10[:,0]   = 0.1 * prod10[:,0]                      # drain 10 % from slot 0
prod10[:,1]   = prod10[:,0]
prod10[:,0]   = 0.                                     # cleared
```

**Century conveyor** (`flux100` / `prod100`): identical structure with 100
slots; drain coefficient `0.01`.

### 5. Time-scaling (:366–371)

`convflux`, `convfluxpft`, `fDeforestToProduct`, `fLulccResidue`,
`cflux_prod10`, `cflux_prod100` are all multiplied by `dt_days / ONE_YEAR`
before return.

---

## JIT entry point

```python
JITTED_OP = jax.jit(stomate_lcchange, static_argnames=("probe_id",))
```

The operator has **no discrete mode flags**. The single `static_argnames` key
is `probe_id` — a trace-only token that the body never reads; it is used solely
to distinguish traces in diagnostic harnesses.

---

## Inputs

| Field | Shape | dtype | INTENT | Notes |
|---|---|---|---|---|
| `dt_days` | `()` | float64 | in | time-step length in days |
| `bm_sapl` | `(nvm, nparts, nelements)` | float64 | in | sapling biomass per PFT/component |
| `veget_cov_max_old` | `(npts, nvm)` | float64 | in | fractional cover at previous time step |
| `veget_cov_max_new` | `(npts, nvm)` | float64 | in | fractional cover at current time step |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | vegetation biomass by component |
| `ind` | `(npts, nvm)` | float64 | inout | individual density |
| `age` | `(npts, nvm)` | float64 | inout | mean stand age |
| `PFTpresent` | `(npts, nvm)` | bool | inout | PFT presence flag |
| `senescence` | `(npts, nvm)` | bool | inout | senescence flag |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | days since growth initiation |
| `everywhere` | `(npts, nvm)` | float64 | inout | fractional seed availability |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO₂-to-biomass flux |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | biomass-to-litter flux |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | inout | daily turnover flux |
| `cn_ind` | `(npts, nvm)` | float64 | inout | C:N ratio per individual |
| `flux10` | `(npts, 10)` | float64 | inout | decade product-pool age fluxes |
| `flux100` | `(npts, 100)` | float64 | inout | century product-pool age fluxes |
| `prod10` | `(npts, 11)` | float64 | inout | decade product-pool stocks (0:10) |
| `prod100` | `(npts, 101)` | float64 | inout | century product-pool stocks (0:100) |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | leaf-age-class fractions |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | long-term NPP |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | previous-year max leaf mass |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | float64 | inout | litter pools |
| `carbon` | `(npts, ncarb, nvm)` | float64 | inout | soil carbon pools |

---

## Outputs (OUTPUT_PORTS)

26 ports total: 6 INTENT(out) + 20 INTENT(inout) re-emitted.

| Port | Shape | dtype | INTENT | Notes |
|---|---|---|---|---|
| `convflux` | `(npts,)` | float64 | out | total immediate carbon flux to atmosphere |
| `cflux_prod10` | `(npts,)` | float64 | out | carbon released from decade product pool |
| `cflux_prod100` | `(npts,)` | float64 | out | carbon released from century product pool |
| `convfluxpft` | `(npts, nvm)` | float64 | out | per-PFT immediate atmosphere flux |
| `fDeforestToProduct` | `(npts, nvm)` | float64 | out | above-ground biomass sent to product pools |
| `fLulccResidue` | `(npts, nvm)` | float64 | out | below-ground biomass sent to residue |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | updated vegetation biomass |
| `ind` | `(npts, nvm)` | float64 | inout | updated individual density |
| `age` | `(npts, nvm)` | float64 | inout | updated mean stand age |
| `PFTpresent` | `(npts, nvm)` | bool | inout | updated PFT presence flag |
| `senescence` | `(npts, nvm)` | bool | inout | updated senescence flag |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | updated growth-initiation timer |
| `everywhere` | `(npts, nvm)` | float64 | inout | updated seed availability |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | updated CO₂-to-biomass flux |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | updated biomass-to-litter flux |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | inout | updated daily turnover flux |
| `cn_ind` | `(npts, nvm)` | float64 | inout | updated C:N ratio |
| `flux10` | `(npts, 10)` | float64 | inout | updated decade age fluxes |
| `flux100` | `(npts, 100)` | float64 | inout | updated century age fluxes |
| `prod10` | `(npts, 11)` | float64 | inout | updated decade product stocks |
| `prod100` | `(npts, 101)` | float64 | inout | updated century product stocks |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | updated leaf-age fractions |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | updated long-term NPP |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | updated previous-year max leaf mass |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | float64 | inout | updated litter pools |
| `carbon` | `(npts, ncarb, nvm)` | float64 | inout | updated soil carbon pools |

---

## Closures (key constants)

| Name | Value | Source | Meaning |
|---|---|---|---|
| `NVM` | 13 | `pft_parameters_var.f90:37` | PFT count (pinned deployment commitment) |
| `NPARTS` | 8 | `constantes_var.f90:161` | biomass components |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | biomass chemical elements |
| `NLEAFAGES` | 4 | `constantes_var.f90:150` | leaf-age classes |
| `NLITT` | 2 | `constantes_var.f90:176` | litter pool types |
| `NLEVS` | 2 | `constantes_var.f90:171` | litter vertical levels |
| `NCARB` | 3 | `constantes_var.f90:182` | soil carbon pool types |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | numerical floor / branch threshold |
| `LARGE_VALUE` | `1.0e33` | `constantes_var.f90:131` | sentinel for `when_growthinit` on new establishment |
| `UNDEF` | `-9999.0` | `constantes_var.f90:125` | sentinel for `when_growthinit` on total reduction |
| `NPP_LONGTERM_INIT` | `10.0` | `constantes_var.f90:762` | initial long-term NPP on new establishment |
| `ONE_YEAR` | `365.2425` | `time.f90:77` + `calendar.f90:70` | days per year (Gregorian default) |
| `IS_TREE` | `(F,T,T,T,T,T,T,T,T,F,F,F,F)` | `pft_parameters.f90:341-344` | tree/grass flag per PFT |
| `CN_SAPL` | `(1.0, 0.5×8, 1.0×4)` | `stomate_data.f90:348-363` | sapling C:N ratio (0.5 trees, 1.0 grasses) |
| `COEFF_LCCHANGE_1` | `(-9999, 0.897, 0.897, 0.597×7, …)` | `constantes_mtc.f90:487-488` | fraction of above-ground loss to immediate flux |
| `COEFF_LCCHANGE_10` | `(-9999, 0.103, 0.103, 0.299×7, …)` | `constantes_mtc.f90:491-492` | fraction to decade product pool |
| `COEFF_LCCHANGE_100` | `(-9999, 0.0, 0.0, 0.104×7, …)` | `constantes_mtc.f90:495-496` | fraction to century product pool |

Biomass-component indices (Fortran 1-based → Python 0-based): `ILEAF=0`,
`ISAPABOVE=1`, `ISAPBELOW=2`, `IHEARTABOVE=3`, `IHEARTBELOW=4`, `IROOT=5`,
`IFRUIT=6`, `ICARBRES=7`, `ICARBON=0`.

---

## Shape-axis encoding

| Axis | Kind | Value | Notes |
|---|---|---|---|
| `npts` | runtime-generic | read from `.shape[0]` at trace time | no cross-cell dependency; body broadcast over leading axis |
| `nvm` | physical-semantic, pinned | `Closures.NVM = 13` | ORCHIDEE 2.0 standard 13-PFT; source uses `getin_p('NVM')` at runtime |
| `nparts` | preserved-as-source | `Closures.NPARTS = 8` | source `PARAMETER` |
| `nelements` | preserved-as-source | `Closures.NELEMENTS = 1` | source `PARAMETER` |
| `nleafages` | preserved-as-source | `Closures.NLEAFAGES = 4` | source `PARAMETER` |
| `nlitt` | preserved-as-source | `Closures.NLITT = 2` | source `PARAMETER` |
| `nlevs` | preserved-as-source | `Closures.NLEVS = 2` | source `PARAMETER` |
| `ncarb` | preserved-as-source | `Closures.NCARB = 3` | source `PARAMETER` |
| product-pool age extents | preserved-as-source | 10/100/11/101 | source body literals (`DO l=0,8` / `DO l=0,98`) |

---

## Provenance

Fortran source-of-record: `src_stomate/stomate_lcchange.f90`, subroutine
`lcchange_main`, lines 76–376, commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.
Single-subroutine target; the Fortran body issues no `CALL` — no helper
subroutines are embedded.

**Scope caveat:** this operator is not yet wired into the active STOMATE chain.
Equivalence testing against the Fortran binary has not been performed.
