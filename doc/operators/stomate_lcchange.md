# stomate_lcchange — land-cover-change carbon flux redistribution

`stomate_lcchange` (STOMATE `stomate_lcchange.f90`, subroutine `lcchange_main`)
computes the carbon fluxes that arise when fractional PFT cover changes between
time steps. When a PFT loses cover, its biomass and litter pools are
proportionally reduced and the displaced carbon is partitioned into immediate
atmosphere flux and into decadal/centennial product pools. When a PFT gains
cover, new establishment biomass is added. The operator is the STOMATE
accounting layer for land-use and land-cover change (LULCC).

The operator is present in the library (`src/orchidee_dgvm/operators/orchidee_stomate_lcchange.py`,
sampler at `src/orchidee_dgvm/samplers/sampler_stomate_lcchange.py`) but is not
wired into the current simulation chain.

## Shared-state I/O

- **Reads:** `veget_cov_max_old`, `veget_cov_max_new`, `biomass`, `ind`, `age`,
  `when_growthinit`, `everywhere`, `co2_to_bm`, `bm_to_litter`,
  `turnover_daily`, `cn_ind`, `flux10`, `flux100`, `prod10`, `prod100`,
  `leaf_frac`, `npp_longterm`, `lm_lastyearmax`, `litter`, `carbon`,
  `PFTpresent`, `senescence`.
- **Writes:** `convflux`, `cflux_prod10`, `cflux_prod100`, `convfluxpft`,
  `fDeforestToProduct`, `fLulccResidue` (all INTENT(out), zero-initialised each
  call); `biomass`, `ind`, `age`, `when_growthinit`, `everywhere`, `co2_to_bm`,
  `bm_to_litter`, `turnover_daily`, `cn_ind`, `flux10`, `flux100`, `prod10`,
  `prod100`, `leaf_frac`, `npp_longterm`, `lm_lastyearmax`, `litter`, `carbon`,
  `PFTpresent`, `senescence` (all INTENT(inout), updated in-place).

## Notes

This operator carries no discrete mode flag. All branching is driven by
continuous input data:

- `delta_veg(j) > min_stomate` → cover-increase branch: new establishment
  biomass is added and pool fractions are rescaled.
- `delta_veg(j) < -min_stomate` → cover-decrease branch: pools are reduced
  proportionally and displaced carbon is split between immediate flux
  (`convflux`) and the product-pool time series (`flux10`, `flux100`).
- `veget_cov_max_old < min_stomate` → new-establishment sub-branch within the
  increase arm.
- `veget_cov_max_new < min_stomate` → total-reduction sub-branch within the
  decrease arm (full elimination of a PFT).

`PFTpresent` and `senescence` are logical (boolean) fields; all other output
ports are float64.

Product-pool age axes are body literals: `flux10` `(npts, 10)`, `flux100`
`(npts, 100)`, `prod10` `(npts, 11)` (0:10), `prod100` `(npts, 101)` (0:100).

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`, `nleafages=4`,
`nlitt=2`, `nlevs=2`, `ncarb=3`.
