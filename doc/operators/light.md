# light — canopy light competition and mortality thinning

`light` implements LPJ-style canopy light competition within ORCHIDEE STOMATE. For each grid point it computes fractional plant cover (`fpc`) for each PFT, determines which individuals are shaded out by the dominant canopy, transfers their biomass to the litter pool, and records mortality. It sits at position 4 in the vegetation-dynamics sequence: fire → kill → gap → **light** → establish → crown → cover.

The operator has two arms selected by `ok_dgvm`. In the DGVM arm, foliage projected cover is computed from individual density (`ind`) and leaf-area index, dominant and suppressed individuals are identified, and suppressed biomass is routed to `bm_to_litter` with `ind` decremented accordingly. In the non-DGVM (static) arm the cover fractions are adjusted without full individual-based bookkeeping.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_light.py` (kernel) and `src/orchidee_dgvm/samplers/sampler_light.py` (sampler).

## Shared-state I/O

**Reads:**
- `dt` — time step (days)
- `veget_cov_max(npts, nvm)` — maximum vegetated cover fraction per PFT
- `fpc_max(npts, nvm)` — maximum FPC per PFT
- `PFTpresent(npts, nvm)` — PFT-presence mask
- `cn_ind(npts, nvm)` — crown area per individual
- `lai(npts, nvm)` — leaf area index
- `maxfpc_lastyear(npts, nvm)` — maximum FPC from the previous year
- `lm_lastyearmax(npts, nvm)` — last-year maximum leaf mass

**Reads and writes (mutated):**
- `ind(npts, nvm)` — number of individuals
- `biomass(npts, nvm, nparts, nelements)` — carbon biomass by pool and element
- `veget_lastlight(npts, nvm)` — vegetation cover at last light-competition call
- `bm_to_litter(npts, nvm, nparts, nelements)` — biomass flux to litter
- `mortality(npts, nvm)` — mortality rate (declared inout; body does not write to it — no-op invariance)

## Notes

**`ok_dgvm` flag** — the primary mode switch. When `True` the full LPJ individual-based light competition runs; when `False` only static cover adjustments are applied. Both arms are implemented.

**`mortality` no-op** — `mortality` is a declared INTENT(inout) port but the subroutine body never writes to it. It passes through unchanged.

**Pinned shape axes:** `nvm=13`, `nparts=8`, `nelements=1`. Per-PFT closure constants (`natural`, `is_tree`, `sla`, `ext_coeff`) are part of the operator configuration, not runtime ports.

**Float64 accumulation** — dense-canopy FPC reductions (`fpc_nat`, `sumfpc_*`) accumulate over the PFT loop; a tolerance of atol=1e-10, rtol=1e-7 is appropriate for cross-implementation comparisons of this operator.
