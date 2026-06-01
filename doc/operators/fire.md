# fire — compute fire-driven biomass loss and CO2 emission

`fire` is a per-cell tendency operator in the ORCHIDEE STOMATE DGVM
(`lpj_fire.f90`). It sits at the head of the vegetation-dynamics sequence
(fire → kill → gap → light → establish → crown → cover) and quantifies how
much standing biomass and litter is consumed by fire each time step, routing
the consumed mass to a CO2 flux and adjusting the INTENT(inout) pools in place.

The operator computes a fire fraction from the fire index and available fire
litter, then applies fire-driven mortality to biomass and litter pools and
accumulates a carbon emission (`co2_fire`). Litter humification and the
structural/metabolic split (`nlitt=2`) and above/below layering (`nlevs=2`)
flow through the `litter` port and its associated lignin index.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_fire.py` (kernel)
and `src/orchidee_dgvm/samplers/sampler_fire.py` (sampler).

## Shared-state I/O

- **Reads:** `litterpart`, `litterhum_daily`, `t2m_daily`, `lignin_struc`,
  `fireindex`, `firelitter`, `biomass`, `ind`, `litter`, `dead_leaves`,
  `bm_to_litter`, `MatrixA`
- **Writes:** `co2_fire` (out), `biomass`, `ind`, `litter`, `dead_leaves`,
  `bm_to_litter`, `MatrixA`, `lignin_struc`, `firelitter` (inout)

Note: `veget_cov_max` appears in the formal argument list but is body-inactive
and is not part of the logical I/O surface.

## Notes

Four scientifically distinct mode combinations exercise different code branches:

| `ok_dgvm` | `disable_fire` | `spinup_analytic` | `lpj_gap_const_mort` | behaviour |
|:-:|:-:|:-:|:-:|:--|
| 1 | 0 | 0 | 0 | DGVM dynamic — real fire-fraction and fire-death branches active |
| 1 | 1 | 0 | 0 | `disable_fire` ON — fire fraction forced to zero (source default) |
| 1 | 0 | 1 | 0 | `spinup_analytic` ON — MatrixA analytic-spinup branch active |
| 0 | 0 | 0 | 1 | `ok_dgvm` OFF + `lpj_gap_const_mort` ON — no dynamic tree-density gate |

Pinned shape axes: `nvm=13`, `nlitt=2`, `nlevs=2`, `nparts=8`,
`nelements=1`, `nbpools=7`.
