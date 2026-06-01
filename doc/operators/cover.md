# cover — carbon-conservation dilution-rescale on coverage change

`cover` rebalances biomass, litter, soil-carbon, and respiration pools whenever
vegetation fractional coverage changes between two consecutive DGVM steps. It
sits at the end of the DGVM vegetation-dynamics sequence (fire → kill → gap →
light → establish → crown → **cover**), reconciling all carbon-cycle pools with
the newly computed `veget_cov_max` before the next timestep begins.

The operator loops over all PFTs and grid points, applying a donor/recipient
dilution: pools from shrinking PFTs are proportionally donated to expanding
PFTs, preserving global carbon mass. The rescale is applied to biomass, litter,
soil-carbon, turnover, and respiration fluxes in a single pass.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_cover.py` (kernel)
and `src/orchidee_dgvm/samplers/sampler_cover.py` (sampler).

## Shared-state I/O

- **Reads:** `cn_ind`, `ind`, `veget_cov_max_old`
- **Writes (in-place update):** `lai`, `litter`, `carbon`, `biomass`,
  `veget_cov_max`, `turnover_daily`, `bm_to_litter`, `co2_to_bm`,
  `co2_fire`, `resp_hetero`, `resp_hetero_litter`, `resp_hetero_soil`,
  `resp_maint`, `resp_growth`, `gpp_daily`

## Notes

**`ok_dgvm` flag.** The entire operator body is gated on `ok_dgvm`. When
`ok_dgvm = False`, cover is a no-op and all pools pass through unchanged. This
flag must be `True` for any DGVM spin-up or transient run.

**`lai` pass-through.** Although `lai` appears in the argument list as an
in-place port, the body neither reads nor writes it; it passes through
unchanged. It is carried for interface symmetry with the rest of the DGVM chain.

**`co2_fire` threading.** `co2_fire` is an in-place port (not a pure output).
The chain must thread it explicitly because it may be updated by both the fire
operator and cover within the same timestep.

**Tolerance.** The donor/recipient dilution involves a chain of einsum, where,
and divide operations over full chain-state tensors; expected numerical agreement
with a reference implementation is `atol=1e-10, rtol=1e-7` (looser than simpler
operators).
