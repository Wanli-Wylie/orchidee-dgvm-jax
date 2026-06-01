# kill — apply fire- and stress-driven PFT mortality

`kill` is the second operator in the ORCHIDEE STOMATE DGVM vegetation-dynamics
sequence (fire → kill → gap → light → establish → crown → cover). It operates
on the output pools left by `fire` and removes individuals whose survival
criteria are not met: it zeros out or reduces biomass for killed PFTs,
transfers their mass to `bm_to_litter`, resets demographic bookkeeping
(`ind`, `age`, `cn_ind`, `RIP_time`, leaf state), and — under the static
(non-DGVM) branch — overwrites `npp_longterm` for grass PFTs.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_kill.py` (kernel)
and `src/orchidee_dgvm/samplers/sampler_kill.py` (sampler).

## Shared-state I/O

- **Reads:** `senescence`, `PFTpresent`, `cn_ind`, `ind`, `RIP_time`, `age`,
  `when_growthinit`, `everywhere`, `veget_cov_max`, `npp_longterm`,
  `leaf_age`, `leaf_frac`, `biomass`, `bm_to_litter`
- **Writes:** `senescence`, `PFTpresent`, `cn_ind`, `ind`, `RIP_time`, `age`,
  `when_growthinit`, `everywhere`, `veget_cov_max`, `npp_longterm`,
  `leaf_age`, `leaf_frac`, `biomass`, `bm_to_litter` (all inout, 14 ports)

Note: `lai` and `whichroutine` appear in the formal argument list but are
body-inactive and are not part of the logical I/O surface.

## Notes

Four mode combinations exercise the two key branch axes:

| `ok_dgvm` | `lpj_gap_const_mort` | behaviour |
|:-:|:-:|:--|
| 1 | 0 | DGVM kill — growth-efficiency mortality, no const-mort |
| 1 | 1 | DGVM kill — constant residence-time mortality |
| 0 | 0 | Static kill + grass NPP longterm overwrite |
| 0 | 1 | Static kill — `lpj_gap_const_mort` suppresses NPP overwrite |

`ok_dgvm` gates the tree-branch DGVM sub-blocks (npp-kill, cold-mort,
spring-frost, individual decay). The grass NPP overwrite is guarded by
`.NOT. ok_dgvm .AND. .NOT. lpj_gap_const_mort`.

Pinned shape axes: `nvm=13`, `nleafages=4`, `nparts=8`, `nelements=1`.

A biomass-conservation residual (`|sum(biomass + bm_to_litter)_post −
_pre| / |..._pre|`) is a useful physical sanity check on each cell after
the operator runs.
