# pftinout — PFT establishment and removal with biomass initialisation

`pftinout` handles the entry and exit of plant functional types (PFTs) at each
grid point: it introduces newly established PFTs (setting initial sapling
biomass, leaf fractions, and demographic state), removes PFTs that have fallen
below viability thresholds, and updates fractional cover availability
(`avail_tree`, `avail_grass`) for the next establishment step. It is a STOMATE
operator in the DGVM vegetation-dynamics sequence and is present in the library
but not currently wired into the active chain.

For expansion (`treat_expansion = 1`), the operator seeds `biomass`, `ind`,
`leaf_frac`, `age`, and `npp_longterm` from a sapling-initialisation closure
(`_compute_bm_sapl`, line-mapped to `stomate_data.f90:252-312`). For removal it
clears those fields to zero and propagates the freed fractional cover back into
the availability pools. Logical presence flags (`PFTpresent`, `senescence`,
`need_adjacent`) are updated accordingly.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_pftinout.py`
(kernel) and `src/orchidee_dgvm/samplers/sampler_pftinout.py` (sampler).

## Shared-state I/O

- **Reads:** `avail_tree`, `avail_grass`, `veget_cov_max`, `everywhere`,
  `PFTpresent`, `ind`, `biomass`, `leaf_frac`, `age`, `npp_longterm`,
  `lm_lastyearmax`, `senescence`, `when_growthinit`, `need_adjacent`,
  `RIP_time`, `co2_to_bm`
- **Writes:** `avail_tree`, `avail_grass`, `biomass`, `ind`, `age`,
  `leaf_frac`, `npp_longterm`, `lm_lastyearmax`, `senescence`, `PFTpresent`,
  `everywhere`, `when_growthinit`, `need_adjacent`, `RIP_time`, `co2_to_bm`,
  `veget_cov_max`

## Notes

**`treat_expansion` flag.** Controls whether the establishment (expansion)
branch fires. When `0`, only the removal branch executes; when `1`, both
branches are active. The sampler exposes this as a mode parameter.

**Shape constraints.** The operator assumes `NbNeighb = 8` (Moore
neighbourhood); the source aborts if this is violated. Canonical shape axes:
`nvm=13`, `NbNeighb=8`, `nleafages=4`, `nparts=8`, `nelements=1`.

**Logical ports.** `senescence`, `PFTpresent`, and `need_adjacent` are boolean
fields; they are carried as `float64` (0.0/1.0) on the shared-state surface for
numerical consistency.

**Chain status.** pftinout is present in the library but not wired into the
current active chain.
