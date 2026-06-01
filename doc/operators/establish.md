# establish — PFT establishment and sapling recruitment

`establish` implements LPJ-style PFT establishment within ORCHIDEE STOMATE. For each grid point it determines which PFTs can establish given climate constraints and available canopy space, recruits new saplings by adding individuals and their associated biomass, and optionally handles herbivore-driven vegetation changes. It sits at position 5 in the vegetation-dynamics sequence: fire → kill → gap → light → **establish** → crown → cover.

Establishment eligibility is gated by bioclimatic constraints and residual canopy gap fraction. When a PFT is eligible, a fixed sapling density is added to `ind` and sapling biomass is distributed across carbon pools in `biomass`. When `treat_expansion` is active, cover expansion by already-present PFTs is also handled. The `ok_herbivores` arm applies additional herbivore-driven removal on top of the base dynamics.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_establish.py` (kernel) and `src/orchidee_dgvm/samplers/sampler_establish.py` (sampler).

## Shared-state I/O

**Reads:**
- `dt` — time step (days)
- `t2m_month(npts, 12)` — monthly mean 2 m air temperature
- `t2m_min_month(npts, 12)` — monthly minimum 2 m temperature
- `precip_lastyear(npts)` — annual precipitation from the previous year
- `lm_lastyearmax(npts, nvm)` — last-year maximum leaf mass
- `last_2yrs_droughtfire(npts)` — drought-fire indicator for the past 2 years
- `fpc_max(npts, nvm)` — maximum FPC per PFT
- `maxfpc_lastyear(npts, nvm)` — maximum FPC from the previous year
- Neighbour-structure arrays (`NbNeighb=8`) for spatial competition

**Reads and writes (mutated):**
- `ind(npts, nvm)` — number of individuals
- `biomass(npts, nvm, nparts, nelements)` — carbon biomass by pool and element
- `PFTpresent(npts, nvm)` — PFT-presence mask
- `senescence(npts, nvm)` — senescence state flag
- `age(npts, nvm)` — mean stand age
- `leaf_frac(npts, nvm, nleafages)` — leaf age-class fractions
- `everywhere(npts, nvm)` — dispersal mask (PFT reachability)
- `bm_to_litter(npts, nvm, nparts, nelements)` — biomass flux to litter
- `cn_ind(npts, nvm)` — crown area per individual

## Notes

**Mode flags** — three flags combine to select the active computation arm:

| `ok_dgvm` | `treat_expansion` | `ok_herbivores` | behaviour |
|:-:|:-:|:-:|:--|
| 1 | 0 | 0 | standard DGVM establishment only |
| 1 | 1 | 0 | establishment + cover expansion by present PFTs |
| 0 | 0 | 0 | no establishment; state passes through unchanged |
| 1 | 0 | 1 | establishment + herbivore-driven removal |

**Pinned shape axes:** `nvm=13`, `NbNeighb=8`, `nleafages=4`, `nparts=8`, `nelements=1`. The probe aborts if `NbNeighb ≠ 8`.
