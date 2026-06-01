> **English** · [中文](../operators-zh/season.md)

# season — seasonal climate statistics and phenological trigger accumulation

`season` (STOMATE `stomate_season.f90:168-1478`) accumulates long-term and
sub-annual climate statistics — temperature, soil moisture, soil temperature,
growing degree days, precipitation, humidity — and uses them to fire or reset
phenological triggers for each PFT. It also embeds the `downward_solar_flux`
helper (`src_global/solar.f90:288-596`) to derive daily downward solar
irradiance from latitude and day-of-year, which feeds the `gdd_init_date`
growing-season boundary detection.

The operator is present in the library (implemented at
`src/orchidee_dgvm/operators/orchidee_season.py`) but is not wired into the
current simulation chain.

## Algorithm summary

The body executes 22 numbered sections per daily timestep. Sections that run
every step:

1. **First-call re-initialization (§1.3):** Each run-state array is guarded by
   an `ABS(SUM(...)) < MIN_STOMATE` predicate. Arrays near zero are
   re-initialized: moisture-availability and temperature averages are seeded
   from the corresponding daily value; dormancy accumulators
   (`gdd_m5_dormance`, `gdd_midwinter`, `ncd_dormance`) are set to `UNDEF`;
   `minmoiavail_thisyear` is set to `LARGE_VALUE`.

2. **Solar flux / `gdd_init_date` update (§ after §1.3):** The embedded
   `_downward_solar_flux` helper evaluates Kepler/orbital-mechanics
   (`ecc=0.016724`, `perh=102.04°`, `xob=23.446°`) and per-cell
   zenith-angle geometry to produce the direct downward shortwave flux
   `solad` (npts,). Where `solad < gdd_init_date[:,1]`, both columns of
   `gdd_init_date` are updated, tracking the day and flux at the annual
   solar minimum (the boundary used to reset growing-degree-day
   accumulators).

3. **Moisture availability (§2):** Linear relaxation — monthly
   (`tau_hum_month=20 d`) and weekly (`tau_hum_week=7 d`). Near-zero values
   (below IEEE-754 `eps`) are flushed to zero for PFTs ≥ 1.

4. **2-metre temperatures (§3):** `tau_longterm` grows as
   `min(tau_longterm + dt, 3 × 365 d)`. `t2m_longterm` is relaxed over
   `tau_longterm` and clamped to `[253.1 K, 303.1 K]`. `t2m_month` and
   `t2m_week` are relaxed over 20 d and 7 d respectively. `Tseason_tmp` and
   `Tseason_length` accumulate warm-season temperature (`t2m_week >
   273.15 K`) every timestep. Spring minimum temperature (`Tmin_spring_time`)
   counts days for broadleaf-summergreen PFTs (leaf_tab=1, pheno_type=2).
   `onset_date` is set to `julian_diff` where `begin_leaves` is true.

5. **Soil temperature and moisture (§4, §5):** Monthly relaxation over 20 d,
   with near-zero flushing.

6. **Growing degree days (§7–§10):**
   - `gdd_from_growthinit` (non-natural PFTs only): accumulates
     `dt × (T − 273.15 K)` while `T > 273.15 K`.
   - `gdd_m5_dormance` (PFTs where all three `pheno_gdd_crit` columns are
     defined): relaxed exponentially with `tau_gdd=40 d`; accumulates
     above a `−5 °C` threshold; reset at the solar minimum date.
   - `gdd_midwinter` (PFTs where `ncdgdd_temp ≠ undef`): accumulates only
     outside the midsummer window (`t2m_month > t2m_week AND t2m_month >
     t2m_longterm`).
   - `ncd_dormance` (same gate): counts cold days up to
     `ncd_max = 3 × 365 d`.
   - `ngd_minus5` (all PFTs): counts warm days above `−5 °C`; decays with
     `tau_ngd=50 d`.

7. **Humidity dormancy (§11):** `hum_min_dormance` tracks the running
   minimum monthly moisture availability; `time_hum_min` counts elapsed days
   since the last minimum was set.

8. **Long-term NPP and turnover (§12, §13):** Relaxed over `tau_longterm`,
   scaled by `ONE_YEAR=365 d` to convert daily fluxes to annual rates.

9. **Weekly GPP (§14):** Relaxed over `tau_gpp_week=7 d`; zeroed where
   `veget_cov_max ≤ 0`.

10. **Annual extremes (§15–§18):** Running max/min moisture availability,
    max weekly GPP, cumulative GDD0, cumulative precipitation — all tracked
    in `_thisyear` arrays.

11. **Leaf-mass max and canopy cover (§19):** `ok_stomate_i` and `ok_dgvm_i`
    gate three arms (see mode flags below). The witnessed deployment
    (`ok_stomate=1, ok_dgvm=0`) executes the §19.3 arm: for each PFT ≥ 1,
    `lm_thisyearmax` is updated where leaf biomass exceeds the current
    maximum. Under DGVM (`ok_dgvm=1`), the §19.2 arm additionally relaxes
    `maxfpc_lastyear` and `lm_thisyearmax` over a per-PFT leaf-lifetime
    timescale and computes fractional natural cover `fracnat`.

12. **Year-end rollover (§21, `last_ts_year` traced):** Dispatched by
    `jax.lax.cond` on the traced `last_ts_year` flag. When true: `_lastyear`
    climatology arrays are relaxed over `tau_climatology=20 yr`; `_thisyear`
    arrays are reset; `Tseason` is computed as `Tseason_tmp / Tseason_length`
    (where the season was non-zero); non-natural PFT entries in
    `maxfpc_lastyear` are zeroed.

13. **Herbivore pressure (§22):** INTENT(out) port `herbivores` is computed
    for natural PFTs from long-term NPP (`npp_longterm`) using a power-law
    HVC formula (`HVC1=0.019`, `HVC2=1.38`). Non-natural PFTs and the bare
    soil tile (PFT 0) receive the saturation sentinel `100 000`. Evergreen
    PFTs use `green_age_ever=2.0`; deciduous use `green_age_dec=0.5`.

## Jitted entry point

```python
JITTED_OP = jax.jit(
    season,
    static_argnames=("probe_id", "ok_stomate_i", "ok_dgvm_i"),
)
```

**Function signature:**
```python
def season(
    inputs: Inputs,
    *,
    last_ts_year: jax.Array | int | bool,
    probe_id: str = "",
    ok_stomate_i: int = 1,   # Closures.OK_STOMATE_DEFAULT
    ok_dgvm_i: int = 0,      # Closures.OK_DGVM_DEFAULT
) -> Outputs:
```

### Static keyword arguments (mode flags)

| Flag | Type | Default | What it gates |
|---|---|---|---|
| `ok_stomate_i` | `int` (static) | `1` | Outer gate on §19 leaf-mass/canopy update. When `0`, `lm_thisyearmax` is set analytically as `lai_max[j] / sla[j]` for each PFT (§19.4 arm). |
| `ok_dgvm_i` | `int` (static) | `0` | Inner gate inside §19. When `1` (DGVM active), `fracnat` is computed and `maxfpc_lastyear`, `lm_thisyearmax` are relaxed over leaf-lifetime timescales (§19.2 arm). When `0`, the simpler §19.3 running-max arm is used. Requires `ok_stomate_i=1` to enter the DGVM arm. |
| `probe_id` | `str` (static) | `""` | Trace-label token; consumed only at JIT compile time, not by the arithmetic body. |

### Traced keyword argument

| Arg | Type | Dispatch |
|---|---|---|
| `last_ts_year` | `jax.Array \| int \| bool` (traced) | Dispatched via `jax.lax.cond` inside the body (§21 year-end rollover). Sampled 50/50. |

## Inputs

### Scalars

| Field | Shape | dtype | Intent | Description |
|---|---|---|---|---|
| `dt` | `()` | float64 | in | Timestep in days. |
| `tau_longterm` | `()` | float64 | inout | Effective window for long-term relaxation (days); grows toward `3 × 365 d`. |
| `julian_diff` | `()` | float64 | in | Day-of-year (from `time.f90`); used in solar-flux and dormancy-reset logic. |

### Active INTENT(in) array ports

| Field | Shape | dtype | Intent | Description |
|---|---|---|---|---|
| `veget_cov` | `(npts, nvm)` | float64 | in | Actual vegetation fractional cover per PFT. |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | Maximum vegetation cover per PFT. |
| `moiavail_daily` | `(npts, nvm)` | float64 | in | Daily moisture availability per PFT. |
| `t2m_daily` | `(npts,)` | float64 | in | Daily 2-m air temperature (K). |
| `tsoil_daily` | `(npts, nslm)` | float64 | in | Daily soil temperature profile (K); `nslm=11` CWRR levels. |
| `soilhum_daily` | `(npts, nslm)` | float64 | in | Daily soil humidity profile; `nslm=11` CWRR levels. |
| `lalo` | `(npts, 2)` | float64 | in | Latitude/longitude (degrees). Column 0 (latitude) used by `_downward_solar_flux`. |
| `precip_daily` | `(npts,)` | float64 | in | Daily precipitation. |
| `npp_daily` | `(npts, nvm)` | float64 | in | Daily NPP per PFT. |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | in | Biomass pools; leaf carbon at `[:, :, ILEAF=0, ICARBON=0]`. |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | float64 | in | Daily biomass turnover. |
| `gpp_daily` | `(npts, nvm)` | float64 | in | Daily GPP per PFT. |
| `when_growthinit` | `(npts, nvm)` | float64 | in | Days since growth initiation (0 = dormant). |
| `begin_leaves` | `(npts, nvm)` | bool | in | Leaf-onset flag for the timestep. |

### INTENT(inout) array ports (read on entry, returned updated)

| Field | Shape | dtype | Description |
|---|---|---|---|
| `maxmoiavail_lastyear` | `(npts, nvm)` | float64 | Annual maximum moisture availability — previous year climatology. |
| `maxmoiavail_thisyear` | `(npts, nvm)` | float64 | Running annual maximum moisture availability — current year. |
| `minmoiavail_lastyear` | `(npts, nvm)` | float64 | Annual minimum moisture availability — previous year climatology. |
| `minmoiavail_thisyear` | `(npts, nvm)` | float64 | Running annual minimum moisture availability — current year. |
| `maxgppweek_lastyear` | `(npts, nvm)` | float64 | Annual maximum weekly GPP — previous year climatology. |
| `maxgppweek_thisyear` | `(npts, nvm)` | float64 | Running annual maximum weekly GPP — current year. |
| `gdd0_lastyear` | `(npts,)` | float64 | Annual GDD above 0 °C — previous year. |
| `gdd0_thisyear` | `(npts,)` | float64 | Running annual GDD above 0 °C — current year. |
| `precip_lastyear` | `(npts,)` | float64 | Total annual precipitation — previous year. |
| `precip_thisyear` | `(npts,)` | float64 | Running annual precipitation total — current year. |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | Annual maximum leaf biomass — previous year. |
| `lm_thisyearmax` | `(npts, nvm)` | float64 | Running annual maximum leaf biomass — current year. |
| `maxfpc_lastyear` | `(npts, nvm)` | float64 | Annual maximum fractional canopy cover — previous year. |
| `maxfpc_thisyear` | `(npts, nvm)` | float64 | Running annual maximum fractional canopy cover — current year. |
| `moiavail_month` | `(npts, nvm)` | float64 | Monthly (20-day) moisture availability. |
| `moiavail_week` | `(npts, nvm)` | float64 | Weekly (7-day) moisture availability. |
| `t2m_longterm` | `(npts,)` | float64 | Long-term temperature (K), clamped to [253.1, 303.1] K. |
| `t2m_month` | `(npts,)` | float64 | Monthly (20-day) 2-m temperature (K). |
| `t2m_week` | `(npts,)` | float64 | Weekly (7-day) 2-m temperature (K). |
| `tsoil_month` | `(npts, nslm)` | float64 | Monthly soil temperature profile. |
| `soilhum_month` | `(npts, nslm)` | float64 | Monthly soil humidity profile. |
| `npp_longterm` | `(npts, nvm)` | float64 | Long-term annual NPP per PFT. |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | float64 | Long-term annual turnover. |
| `gpp_week` | `(npts, nvm)` | float64 | Weekly (7-day) GPP per PFT. |
| `gdd_m5_dormance` | `(npts, nvm)` | float64 | GDD accumulator above −5 °C (dormancy exit criterion). |
| `gdd_midwinter` | `(npts, nvm)` | float64 | GDD accumulator during the cold season (midwinter chilling). |
| `ncd_dormance` | `(npts, nvm)` | float64 | Number of cold days during dormancy. |
| `ngd_minus5` | `(npts, nvm)` | float64 | Number of growing days above −5 °C (exponential decay). |
| `time_hum_min` | `(npts, nvm)` | float64 | Days elapsed since last moisture minimum was set. |
| `hum_min_dormance` | `(npts, nvm)` | float64 | Minimum monthly moisture availability reached in dormancy. |
| `gdd_init_date` | `(npts, 2)` | float64 | Column 0: day-of-year at solar minimum; column 1: flux at solar minimum. |
| `gdd_from_growthinit` | `(npts, nvm)` | float64 | GDD accumulated since growth initiation (non-natural PFTs only). |
| `Tseason` | `(npts,)` | float64 | Mean temperature of the warm season (computed at year-end). |
| `Tseason_tmp` | `(npts,)` | float64 | Running warm-season temperature sum. |
| `Tseason_length` | `(npts,)` | float64 | Running warm-season duration (days). |
| `Tmin_spring_time` | `(npts, nvm)` | float64 | Days into spring for broadleaf-summergreen PFTs. |
| `onset_date` | `(npts, nvm)` | float64 | Day-of-year of leaf onset; 0 outside leaf onset. |

## Output ports (`OUTPUT_PORTS`)

39 ports total: 38 INTENT(inout) re-emitted post-update + 1 INTENT(out).

| Port | Shape | INTENT | Description |
|---|---|---|---|
| `tau_longterm` | `()` | inout | Updated effective long-term window. |
| `t2m_longterm` | `(npts,)` | inout | Updated long-term temperature. |
| `t2m_month` | `(npts,)` | inout | Updated monthly temperature. |
| `t2m_week` | `(npts,)` | inout | Updated weekly temperature. |
| `Tseason` | `(npts,)` | inout | Mean warm-season temperature (updated at year-end). |
| `Tseason_tmp` | `(npts,)` | inout | Running warm-season temperature sum. |
| `Tseason_length` | `(npts,)` | inout | Running warm-season duration. |
| `gdd0_lastyear` | `(npts,)` | inout | GDD0 previous year (rolled at year-end). |
| `gdd0_thisyear` | `(npts,)` | inout | Running GDD0 current year. |
| `precip_lastyear` | `(npts,)` | inout | Total precipitation previous year. |
| `precip_thisyear` | `(npts,)` | inout | Running precipitation total current year. |
| `moiavail_month` | `(npts, nvm)` | inout | Monthly moisture availability. |
| `moiavail_week` | `(npts, nvm)` | inout | Weekly moisture availability. |
| `maxmoiavail_lastyear` | `(npts, nvm)` | inout | Max moisture availability previous year. |
| `maxmoiavail_thisyear` | `(npts, nvm)` | inout | Running max moisture availability current year. |
| `minmoiavail_lastyear` | `(npts, nvm)` | inout | Min moisture availability previous year. |
| `minmoiavail_thisyear` | `(npts, nvm)` | inout | Running min moisture availability current year. |
| `maxgppweek_lastyear` | `(npts, nvm)` | inout | Max weekly GPP previous year. |
| `maxgppweek_thisyear` | `(npts, nvm)` | inout | Running max weekly GPP current year. |
| `lm_lastyearmax` | `(npts, nvm)` | inout | Max leaf biomass previous year. |
| `lm_thisyearmax` | `(npts, nvm)` | inout | Running max leaf biomass current year. |
| `maxfpc_lastyear` | `(npts, nvm)` | inout | Max canopy cover previous year. |
| `maxfpc_thisyear` | `(npts, nvm)` | inout | Running max canopy cover current year. |
| `npp_longterm` | `(npts, nvm)` | inout | Long-term NPP per PFT. |
| `gpp_week` | `(npts, nvm)` | inout | Weekly GPP per PFT. |
| `gdd_m5_dormance` | `(npts, nvm)` | inout | GDD accumulator above −5 °C. |
| `gdd_midwinter` | `(npts, nvm)` | inout | Midwinter GDD accumulator. |
| `ncd_dormance` | `(npts, nvm)` | inout | Cold-day count during dormancy. |
| `ngd_minus5` | `(npts, nvm)` | inout | Warm-day count (decaying). |
| `time_hum_min` | `(npts, nvm)` | inout | Days since moisture minimum. |
| `hum_min_dormance` | `(npts, nvm)` | inout | Minimum dormancy moisture availability. |
| `gdd_from_growthinit` | `(npts, nvm)` | inout | GDD since growth initiation. |
| `gdd_init_date` | `(npts, 2)` | inout | Solar-minimum day and flux. |
| `Tmin_spring_time` | `(npts, nvm)` | inout | Spring day counter for broadleaf-summergreen PFTs. |
| `onset_date` | `(npts, nvm)` | inout | Day-of-year of leaf onset. |
| `herbivores` | `(npts, nvm)` | **out** | Herbivore pressure index (days); 100 000 sentinel for non-natural PFTs. |
| `tsoil_month` | `(npts, nslm)` | inout | Monthly soil temperature profile. |
| `soilhum_month` | `(npts, nslm)` | inout | Monthly soil humidity profile. |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | inout | Long-term annual turnover. |

## Key source-pinned constants (`Closures`)

| Name | Value | Meaning |
|---|---|---|
| `NVM` | `13` | Number of PFTs (pinned; static-unrolls the per-PFT loops). |
| `TAU_CLIMATOLOGY` | `20.0` | Relaxation window (years) for `_lastyear` climatology arrays. |
| `TAU_HUM_MONTH` | `20.0` | Relaxation window (days) for monthly moisture availability. |
| `TAU_HUM_WEEK` | `7.0` | Relaxation window (days) for weekly moisture availability. |
| `TAU_T2M_MONTH` | `20.0` | Relaxation window (days) for monthly 2-m temperature. |
| `TAU_T2M_WEEK` | `7.0` | Relaxation window (days) for weekly 2-m temperature. |
| `TAU_GPP_WEEK` | `7.0` | Relaxation window (days) for weekly GPP. |
| `TAU_GDD` | `40.0` | Exponential decay timescale (days) for `gdd_m5_dormance`. |
| `TAU_NGD` | `50.0` | Exponential decay timescale (days) for `ngd_minus5`. |
| `COEFF_TAU_LONGTERM` | `3.0` | `tau_longterm_max = 3 × ONE_YEAR = 1095 d`. |
| `TLONG_REF_MIN` | `253.1` | Lower clamp (K) for `t2m_longterm`. |
| `TLONG_REF_MAX` | `303.1` | Upper clamp (K) for `t2m_longterm`. |
| `NCD_MAX_YEAR` | `3.0` | `ncd_max = 3 × 365 d`; ceiling for `ncd_dormance`. |
| `GDD_THRESHOLD` | `5.0` | Temperature offset (°C) defining the −5 °C GDD base. |
| `HVC1` | `0.019` | Herbivore consumption coefficient (power-law prefactor). |
| `HVC2` | `1.38` | Herbivore consumption exponent (power-law). |
| `GREEN_AGE_EVER` | `2.0` | Green-age multiplier for evergreen PFTs (pheno_model='none'). |
| `GREEN_AGE_DEC` | `0.5` | Green-age multiplier for deciduous PFTs. |
| `ECC` | `0.016724` | Orbital eccentricity (solar.f90 default). |
| `PERH` | `102.04` | Longitude of perihelion (degrees, solar.f90 default). |
| `XOB` | `23.446` | Obliquity (degrees, solar.f90 default). |
| `LARGE_VALUE` | `1.0e33` | Sentinel used to initialize `minmoiavail_thisyear`. |
| `UNDEF` | `−9999.0` | Sentinel for unset dormancy accumulators. |

## Shape-axis encoding

| Axis | Kind | Value | Notes |
|---|---|---|---|
| `npts` | runtime-generic | read from `.shape[0]` | Spatial extent; never a `Closures` attribute. |
| `nvm` | pinned | `13` | Physical-semantic; per-PFT loops static-unrolled by Python `for`. |
| `nslm` | runtime from shape | `11` (CWRR deployment) | Carried by `tsoil_*` and `soilhum_*` arrays; read from `.shape` at trace time. |
| `nparts` | runtime from shape | source-declared extent | Carried by `biomass` and `turnover_*` arrays. |
| `nelements` | runtime from shape | source-declared extent | Carried by `biomass` and `turnover_*` arrays. |

## Provenance

Fortran source-of-record: `SUBROUTINE season`
@ `src_stomate/stomate_season.f90:168-1478`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Embedded helper: `downward_solar_flux` @ `src_global/solar.f90:288-596`.

The body does **not** implement `firstcall_season` as a runtime branch —
it is witnessed as always-true and its guarded block is realized
unconditionally. The `t2m_min_daily` INTENT(in) port is body-inactive and
dropped from `Inputs`. The `time_lowgpp` DO loop (`:693-710`) is fully
commented out in the source (NVMODIF) and produces no JAX operation. The
`sumfpc` scaling block (`:1366-1377`) is also commented out — no op.
