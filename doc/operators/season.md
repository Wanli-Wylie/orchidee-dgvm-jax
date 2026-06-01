# season — seasonal climate statistics and phenological trigger accumulation

`season` (STOMATE `stomate_season.f90`) accumulates long-term and monthly
climate statistics — temperature, soil moisture, soil temperature, growing
degree days, humidity — and uses them to fire or reset phenological triggers
for each PFT. It also embeds the `downward_solar_flux` helper
(`src_global/solar.f90`) to derive daily solar irradiance from latitude and
day-of-year, which feeds the growing-season heat sum accumulation.

The operator is present in the library (`src/orchidee_dgvm/operators/orchidee_season.py`,
sampler at `src/orchidee_dgvm/samplers/sampler_season.py`) but is not wired
into the current simulation chain.

## Shared-state I/O

- **Reads:** `t2m_daily`, `t2m_min_daily`, `t2m_max_daily`, `tsoil_daily`
  `(npts, nslm)`, `soilhum_daily` `(npts, nslm)`, `precip_daily`,
  `gpp_daily`, `when_growthinit`, `PFTpresent`, `leaf_frac`, `lm_lastyearmax`,
  `everywhere`, `herbivores` — plus scalar inputs `day_of_year`, `latitude`,
  `tau_longterm`, `LastTsYear`.
- **Writes:** `t2m_longterm`, `t2m_month`, `t2m_week`, `tsoil_month`
  `(npts, nslm)`, `soilhum_month` `(npts, nslm)`, `precip_longterm`,
  `precip_month`, `gdd_midwinter`, `gdd_from_leafout`, `gdd_m5c`, `gdd_init_date`
  `(npts, 2)`, `time_lowgpp`, `time_hum_min`, `hum_min_dormance`,
  `npp_longterm`, `lm_lastyearmax`, `litter_longterm`, `gpp_week`,
  `when_growthinit`, `leaf_frac`, `herbivores`, `tau_longterm`.

## Notes

`season` is unusual among STOMATE operators in carrying the `nslm=11`
(soil-moisture-level) axis on four ports: `tsoil_daily`, `soilhum_daily`,
`tsoil_month`, `soilhum_month`. The value `nslm=11` reflects the CWRR
multi-layer soil hydrology deployment.

`gdd_init_date` has shape `(npts, 2)`, encoding a half-day-of-year plus a
sentinel value per grid cell.

The only swept mode dimension is `LastTsYear` (the year-boundary flag). When
true, long-term averages are updated and growing-degree-day accumulators are
reset. The flags `firstcall_season`, `ok_stomate`, and `ok_dgvm` are pinned to
deployment defaults.

Pinned shape axes: `nvm=13`, `nslm=11`, `nparts=8`, `nelements=1`.
