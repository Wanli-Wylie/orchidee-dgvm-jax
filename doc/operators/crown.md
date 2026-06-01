> **English** · [中文](../operators-zh/crown.md)

# crown — pipe-model crown geometry update

`crown` applies the pipe model to update tree crown geometry within ORCHIDEE STOMATE. For each natural-tree PFT slot where an individual is present and has sufficient wood mass (`woodmass_ind > MIN_STOMATE`), it derives stem diameter (`dia`), tree height (`height`), and crown area per individual (`cn_ind`) from the pipe-model allometric relations. For grass PFT slots, `cn_ind` is set to 1 wherever the PFT is present. It sits at position 6 in the vegetation-dynamics sequence: fire → kill → gap → light → establish → **crown** → cover.

The operator is pure geometry: it reads wood mass and presence, writes height and crown area, and has no stochastic or climate-dependent branching. The pipe-model constants (PIPE_DENSITY, PIPE_TUNE1–3, PIPE_TUNE_EXP_COEFF, MAXDIA) and PFT-type flags (NATURAL, IS_TREE) are fixed configuration, not runtime ports.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_crown.py`.

Fortran source of record: `lpj_crown.f90`, `SUBROUTINE crown`.

## Algorithm

The body computes three intermediate quantities from `woodmass_ind`, then selects outputs via two Boolean masks.

**Stem diameter** (from pipe-model biomass–diameter relation):

```
safe_wood  = max(woodmass_ind, MIN_STOMATE)          # guard against near-zero
pipe_base  = PIPE_DENSITY * PI / 4 * PIPE_TUNE2
dia        = (safe_wood / pipe_base) ** (1 / (2 + PIPE_TUNE3))
```

**Tree height** (power-law of diameter):

```
height_tree = PIPE_TUNE2 * dia ** PIPE_TUNE3
```

**Crown area per individual** (capped by MAXDIA):

```
cn_tree = PIPE_TUNE1 * min(dia, MAXDIA[pft]) ** PIPE_TUNE_EXP_COEFF
```

**Output selection** — two mutually-exclusive masks are applied over the `(npts, nvm)` grid:

| Mask | Condition | `cn_ind` written | `height` written |
|------|-----------|-----------------|-----------------|
| `tree_active` | `pft_loop & IS_TREE & NATURAL & PFTpresent & live_wood` | `cn_tree` | `height_tree` |
| `grass_active` | `pft_loop & ~IS_TREE & PFTpresent` | `1.0` | unchanged |
| neither | all other cells | `0.0` (initialised) | unchanged |

where `live_wood = woodmass_ind > MIN_STOMATE` and `pft_loop = (pft_index >= 1)` (PFT 0 is bare soil and is excluded).

## JIT entry point

```python
JITTED_OP = jax.jit(crown, static_argnames=("probe_id",))
```

`probe_id` is a trace-only string used for diagnostic labelling; it is deleted at the top of the body and never enters any numeric computation. There are **no mode flags** — `crown` has a single execution path. Values such as `ok_dgvm` and `lpj_gap_const_mort` are baked into the closure as constants (standard DGVM-on configuration); there is no runtime dispatch on these values.

## Inputs

| Field | Shape | dtype | INTENT | Notes |
|-------|-------|-------|--------|-------|
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT-presence mask; contributes to both `tree_active` and `grass_active` |
| `ind` | `(npts, nvm)` | float64 | in | Number of individuals per PFT; present in the port surface but **not consumed** by the geometry body |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | in | Carbon biomass pools; present in the subroutine signature but **not consumed** by the geometry body |
| `woodmass_ind` | `(npts, nvm)` | float64 | in | Per-individual wood mass (g C m⁻²); the sole numeric driver of the pipe-model computation |
| `veget_cov_max` | `(npts, nvm)` | float64 | inout | Declared INTENT(inout) in the Fortran dummy argument list but **never written** by the body (body-inactive INOUT); carried in the port surface for interface compatibility only |
| `height` | `(npts, nvm)` | float64 | inout | Tree height (m); overwritten for `tree_active` cells, unchanged elsewhere |

`cn_ind` is **not** an input field — it is initialised as `jnp.zeros_like(woodmass_ind)` inside the body and returned as an output.

## Output ports

`OUTPUT_PORTS = ("cn_ind", "height")`

| Port | Shape | dtype | Written when |
|------|-------|-------|-------------|
| `cn_ind` | `(npts, nvm)` | float64 | `tree_active` cells → `cn_tree`; `grass_active` cells → `1.0`; all others → `0.0` |
| `height` | `(npts, nvm)` | float64 | `tree_active` cells → `height_tree`; all others → unchanged from input |

`veget_cov_max` appears in the Fortran signature as INTENT(inout) but the body never writes to it; it is excluded from `OUTPUT_PORTS` so the JAX op and the Fortran probe agree on the minimal mutated set.

## Closures constants

| Name | Value | Meaning |
|------|-------|---------|
| `MIN_STOMATE` | `1.0e-8` | Threshold below which wood mass is treated as zero (avoids divide-by-near-zero) |
| `PIPE_DENSITY` | `2.0e5` | Pipe-model wood density coefficient |
| `PIPE_TUNE1` | `100.0` | Crown-area scaling coefficient (`cn_tree` pre-factor) |
| `PIPE_TUNE2` | `40.0` | Height scaling coefficient; also appears in `pipe_base` and as the height pre-factor |
| `PIPE_TUNE3` | `0.5` | Height–diameter power-law exponent |
| `PIPE_TUNE_EXP_COEFF` | `1.6` | Crown-area diameter exponent |
| `PI` | `3.141592653589793` | π, used in `pipe_base` |
| `UNDEF` | `-9999.0` | Sentinel value; used as `MAXDIA` for non-tree PFTs |
| `NVM` | `13` | Pinned PFT axis length |
| `NPARTS` | `8` | Pinned biomass-parts axis length |
| `NELEMENTS` | `1` | Pinned elements axis length |

`MAXDIA` is a length-13 PFT table: `1.0` for PFTs 1–8 (trees), `-9999.0` (UNDEF sentinel) for PFTs 0, 9–12 (bare soil and non-trees). The `min(dia, MAXDIA)` cap in `cn_tree` therefore only activates for trees, and only when `dia` exceeds 1.0 m.

## Shape-axis encoding

| Axis | Status | Value |
|------|--------|-------|
| `npts` | runtime-generic | read from `.shape[0]` at trace time |
| `nvm` | pinned | `Closures.NVM = 13` |
| `nparts` | pinned | `Closures.NPARTS = 8` |
| `nelements` | pinned | `Closures.NELEMENTS = 1` |

## Notes

**Pattern composition:** `crown = D1 ∘ A5` — D1 applies the per-cell tree mask (`PFTpresent & live_wood`) and per-PFT table masks (`IS_TREE`, `NATURAL`); A5 fuses the Fortran `DO j = 2, nvm` loop into a vectorised `pft_loop` mask broadcast over the `npts` axis.

**Exact geometry** — crown involves no chained reductions or branch ambiguity, so cross-implementation comparisons should hold to atol=1e-12, rtol=1e-12.
