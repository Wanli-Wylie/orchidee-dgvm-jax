# prescribe — prescribe PFT establishment and biomass at initialization

`prescribe` (STOMATE `stomate_prescribe.f90`) handles forced initialisation of
plant functional types: it sets initial biomass pools, fractional cover, and
establishment state for each PFT at the start of a simulation or after a
restart, according to whether the run uses the dynamic vegetation module
(`ok_dgvm`) and whether a restart file is present.

The operator is present in the library (`src/orchidee_dgvm/operators/orchidee_prescribe.py`,
sampler at `src/orchidee_dgvm/samplers/sampler_prescribe.py`) but is not wired
into the current simulation chain.

## Shared-state I/O

- **Reads:** `veget_cov_max`, `ind`, `cn_ind`, `bm_sapl`, `PFTpresent`,
  `everywhere`, `when_growthinit`, `leaf_frac`, `age`, `biomass`,
  `lm_lastyearmax`, `npp_longterm`, `senescence` — plus closure parameters
  `natural`, `is_tree`, `pheno_code`, `maxdia` (per-PFT registry constants).
- **Writes:** `ind`, `biomass`, `leaf_frac`, `age`, `when_growthinit`,
  `lm_lastyearmax`, `npp_longterm`, `co2_to_bm` — updated in-place for the
  PFTs whose cover or establishment state is being prescribed.

## Notes

The operator's behaviour is controlled by three boolean mode flags:

| Flag | Effect |
|------|--------|
| `ok_dgvm` | When true, dynamic vegetation is active; prescribed initialisation applies only to non-dynamic PFTs. When false, all PFT covers are prescribed. |
| `lpj_gap_const_mort` | Selects constant-mortality branch for LPJ-GAP closure. |
| `restart_none` | When true, no restart file is present; full initialisation is performed. When false, only missing or zero-cover PFTs are re-initialised. |

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`, `nleafages=4`.
