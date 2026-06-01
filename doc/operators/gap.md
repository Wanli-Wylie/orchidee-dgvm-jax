# gap — compute background gap mortality and transfer biomass to litter

`gap` is the third operator in the ORCHIDEE STOMATE DGVM vegetation-dynamics
sequence (fire → kill → gap → light → establish → crown → cover), corresponding
to `lpj_gap.f90`. It computes a per-PFT mortality rate from either
growth-efficiency (default DGVM) or a constant residence time, reduces
individual density (`ind`) accordingly, transfers the lost biomass to
`bm_to_litter`, and emits a `mortality` diagnostic.

Under the DGVM tree branch (`ok_dgvm=1`), gap mortality integrates cold
stress, spring-frost damage, and npp-based growth-efficiency kill. Under the
grass branch (`.NOT. ok_dgvm .AND. .NOT. lpj_gap_const_mort`), a simplified
grass mortality rule fires instead. The `lpj_gap_const_mort` flag replaces
the growth-efficiency formula with a fixed `dt / (residence_time * one_year)`
rate for tree PFTs.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_gap.py` (kernel)
and `src/orchidee_dgvm/samplers/sampler_gap.py` (sampler).

## Shared-state I/O

- **Reads:** `npp_longterm`, `turnover_longterm`, `lm_lastyearmax`,
  `PFTpresent`, `t2m_min_daily`, `Tmin_spring_time`, `biomass`, `ind`,
  `bm_to_litter`
- **Writes:** `mortality` (out), `biomass`, `ind`, `bm_to_litter` (inout)

All 6 INTENT(in) ports listed above are read by the operator body. Closure
values (`ok_dgvm`, `lpj_gap_const_mort`, PFT tables `is_tree`, `sla`,
`residence_time`, `tmin_crit`, `availability_fact`, `leaf_tab`, `pheno_type`,
and physical constants `one_year`, `min_stomate`) are baked into the kernel.

## Notes

Four mode combinations exercise the two key branch axes:

| `ok_dgvm` | `lpj_gap_const_mort` | behaviour |
|:-:|:-:|:--|
| 1 | 0 | DGVM tree branch — growth-efficiency mortality (default) |
| 1 | 1 | DGVM tree branch — constant residence-time mortality |
| 0 | 0 | Non-DGVM — grass branch active, growth-efficiency |
| 0 | 1 | Non-DGVM — constant mortality, grass branch suppressed |

`ok_dgvm` toggles the full suite of DGVM-only sub-blocks (npp-kill,
cold-mort, spring-frost, individual decay) and controls whether the grass
branch is reachable. `lpj_gap_const_mort` selects the tree-branch mortality
formula independently.

Pinned shape axes: `nvm=13`, `nparts=8`, `nelements=1`.

Appropriate numerical tolerance for gap outputs is `atol=1e-10, rtol=1e-8`
(slightly looser than simpler operators because `mortality` is a multi-step
product and `biomass`/`bm_to_litter` accumulate more floating-point operations).
