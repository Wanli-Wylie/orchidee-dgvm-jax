# phenology — leaf-onset and senescence scheduling

`phenology` determines when each PFT initiates leaf growth (`begin_leaves`) and
drives the seasonal transitions of `leaf_frac` and associated carbon states. It
dispatches to one of six per-PFT onset models (evergreen, summergreen,
raingreen, monoModel, grass, crop) based on the PFT-parameter field
`pheno_model`, and updates `when_growthinit` and `senescence` flags. It is a
STOMATE operator in the DGVM sequence and is present in the library but not
currently wired into the active chain.

The driver iterates over PFTs, selects the appropriate onset branch, and applies
the resulting leaf-age redistribution to `leaf_frac`. Evergreen PFTs with
`always_init = True` receive a biomass/CO2 inject at the last timestep of the
year (the §4-preamble block), controlled by the `last_ts_year` flag.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_phenology.py`
(kernel) and `src/orchidee_dgvm/samplers/sampler_phenology.py` (sampler).

## Shared-state I/O

- **Reads:** `PFTpresent`, `everywhere`, `t2m_longterm`, `t2m_month`,
  `t2m_week`, `gdd_midwinter`, `gdd_m5_dormance`, `ncd_dormance`,
  `moiavail_month`, `moiavail_week`, `when_growthinit`, `leaf_frac`,
  `senescence`, `biomass`, `co2_to_bm`, `dt`, `last_ts_year`
- **Writes:** `leaf_frac`, `when_growthinit`, `senescence`, `begin_leaves`,
  `biomass`, `co2_to_bm`

## Notes

**`last_ts_year` flag.** When `1` (final timestep of the calendar year), the
evergreen-recovery block injects biomass and CO2 for PFTs with
`pheno_model == "none"` and `always_init == True`. This gate is the only
behavioural mode exposed as a sampler parameter.

**`begin_leaves` type.** `begin_leaves` is a boolean field in the source;
the shared-state surface carries it as `float64` (0.0/1.0) for numerical
consistency across the chain.

**Shape constraints.** Canonical shape axes: `nvm=13`, `nleafages=4`,
`nparts=8`, `nelements=1`. Timestep `dt` is held at `1.0 day` as a
source-admissible default.

**Chain status.** phenology is present in the library but not wired into the
current active chain.
