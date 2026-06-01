# crown — pipe-model crown geometry update

`crown` applies the pipe model to update tree crown geometry within ORCHIDEE STOMATE. For each natural-tree PFT slot where a individual is present and has sufficient wood mass (`woodmass_ind > min_stomate`), it derives stem diameter (`dia`), tree height (`height`), and crown area per individual (`cn_ind`) from the pipe-model allometric relations. For grass PFT slots, `cn_ind` is set to 1 wherever the PFT is present. It sits at position 6 in the vegetation-dynamics sequence: fire → kill → gap → light → establish → **crown** → cover.

The operator is pure geometry: it reads woodmass and presence, writes height and crown area, and has no stochastic or climate-dependent branching. The pipe-model constants (PIPE_DENSITY, PIPE_TUNE1–3, PIPE_TUNE_EXP_COEFF, MAXDIA) and PFT-type flags (NATURAL, IS_TREE) are fixed configuration, not runtime ports.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_crown.py` (kernel) and `src/orchidee_dgvm/samplers/sampler_crown.py` (sampler).

## Shared-state I/O

**Reads:**
- `PFTpresent(npts, nvm)` — PFT-presence mask
- `woodmass_ind(npts, nvm)` — per-individual wood mass (drives the pipe-model diameter computation)
- `ind(npts, nvm)` — number of individuals (read by error-handling paths only; not consumed by the geometry body)
- `biomass(npts, nvm, nparts, nelements)` — carbon biomass (present in the subroutine signature but not consumed by the geometry body)

**Reads and writes (mutated):**
- `height(npts, nvm)` — tree height; overwritten for natural-tree PFTs where `woodmass_ind > min_stomate`
- `cn_ind(npts, nvm)` — crown area per individual; initialised to zero, then set for all present PFTs

**Declared inout but body-inactive:**
- `veget_cov_max(npts, nvm)` — present in the Fortran dummy argument list but never written by the body; left unchanged

## Notes

**No mode flags** — `crown` has a single execution path. Both `ok_dgvm` and `lpj_gap_const_mort` are baked into the closure as constants (standard DGVM-on configuration); there is no runtime dispatch on these values.

**Two-branch WHERE mask** — for natural-tree PFT slots the body applies a WHERE mask that routes cells with `woodmass_ind > min_stomate` through the pipe-model computation and leaves cells below threshold unchanged. The sampler draws ~30% of natural-tree cells below `min_stomate` to exercise both branches.

**Pinned shape axes:** `nvm=13`, `nparts=8`, `nelements=1`. `npts` is runtime-generic.

**Exact geometry** — crown involves no chained reductions or branch ambiguity, so cross-implementation comparisons should hold to atol=1e-12, rtol=1e-12.
