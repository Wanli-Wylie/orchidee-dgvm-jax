> **English** · [中文](../operators-zh/prescribe.md)

# prescribe — prescribe PFT establishment and biomass at initialization

`prescribe` (STOMATE `stomate_prescribe.f90:90-346`) handles forced
initialisation of plant functional types: it computes crown area and individual
density from allometric pipe-model relations, then seeds initial biomass pools,
leaf-age fractions, and establishment state for each PFT at the start of a
simulation (when no restart file is present).

The operator is present in the library (implemented at
`src/orchidee_dgvm/operators/orchidee_prescribe.py`) but is not wired into the
current simulation chain.

## Algorithm summary

The body executes two sequential blocks, both static-unrolled over PFTs
(`j = 1 … nvm-1`; the j = 0 bare-soil slot is always skipped).

**Block 1 — crown area and density update** (source `:126-248`, always
executed)

For each PFT under the L1 gate (see mode flags below), `cn_ind` is first reset
to zero.  For tree PFTs with positive cover (`veget_cov_max > 0`), wood mass is
computed as the sum of sap-above, sap-below, heart-above, and heart-below carbon
pools multiplied by `veget_cov_max`.  When wood mass exceeds `MIN_STOMATE`, the
pipe-model equations derive stem diameter and crown area (`cn_ind`) and
individual density (`ind`).  A consistency check (`cn_ind * ind > 1.002 *
veget_cov_max`) triggers a recalculation of `ind` by a fixed-point branch.
When wood mass is effectively zero, `cn_ind` falls back to the maximum value
(`pipe_tune1 * maxdia^pipe_tune_exp_coeff`).  For grass PFTs, `cn_ind` is set
to 1 wherever cover is positive.  Finally, individual density is uniformly
recomputed as `ind = veget_cov_max / cn_ind` (zero elsewhere).

**Block 2 — first-call initialization** (source `:255-342`, entered only when
`firstcall_prescribe = TRUE` and no restart file is present)

For each PFT under the static-vegetation gate (see mode flags), cells where
cover exceeds `MIN_STOMATE` and all carbon pools are zero receive a prescription:

- *Tree PFTs*: all biomass compartments are seeded from `bm_sapl * bm_sapl_rescale * ind / veget_cov_max`.
  For seasonally phenological trees (`pheno_code != 0`), leaf biomass and the
  first leaf-age fraction are zeroed (leaves are absent at start-of-season).
  `when_growthinit` is set to `LARGE_VALUE`.  `co2_to_bm` is incremented by the
  total prescribed carbon per unit time (`sum(biomass[...,icarbon]) / dt`).
- *Grass PFTs*: only the carbon-reserve compartment (`icarbres`) is seeded from
  `bm_sapl[icarbres] * ind / veget_cov_max`.  Leaf-age fractions and
  `when_growthinit` are handled identically to the tree case.
- In both cases, `PFTpresent` is set `True` and `everywhere` is set to 1 for
  all cells where cover exceeds `MIN_STOMATE`.

Pattern composition (from module docstring): `prescribe = D2 (mode-flag gates)
∘ D1 (per-cell / per-PFT predicates) ∘ A5 (per-PFT static-unrolled per-cell
columnwise arithmetic)`.  There is no cross-cell read-after-write.

## JIT entry point

```python
JITTED_OP = jax.jit(
    prescribe,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i",
                     "restart_none_i"),
)
```

The function signature is:

```python
def prescribe(
    inputs: Inputs,
    *,
    ok_dgvm_i: int = 0,
    lpj_gap_const_mort_i: int = 1,
    restart_none_i: int = 1,
    probe_id: str = "",
) -> Outputs:
```

### Mode flags (static keyword arguments)

All three flags are `int` (0/1) folded at trace time; different integer values
produce distinct compiled graphs.

| Flag | Default | Gates |
|------|---------|-------|
| `ok_dgvm_i` | `0` | **Block 1 L1 gate** (`:130`): the crown/density update runs for a PFT when `(not ok_dgvm AND lpj_gap_const_mort) OR (not natural[j])`. When `ok_dgvm=True` and `lpj_gap_const_mort=False` and `natural[j]=True`, the whole crown block is bypassed. **Block 2 static-veg gate** (`:270`): when `ok_dgvm=False`, all PFTs receive prescription; when `ok_dgvm=True`, only non-natural PFTs with positive cover are prescribed. |
| `lpj_gap_const_mort_i` | `1` | Contributes to the L1 gate conjunction in Block 1: `(not ok_dgvm AND lpj_gap_const_mort)`. Selects the constant-mortality LPJ-GAP branch. |
| `restart_none_i` | `1` | Gates Block 2 entirely: when `restart_none=True` (no restart file) and `firstcall=True`, the first-call initialization executes. When `restart_none=False`, Block 2 is skipped. |
| `probe_id` | `""` | Trace-only label; not consumed by the numerical body. |

## Inputs

| Field | Shape | Dtype | Intent | Description |
|-------|-------|-------|--------|-------------|
| `veget_cov_max` | `(npts, nvm)` | float64 | in | Maximum fractional vegetation cover per PFT, 0–1 |
| `dt` | `()` | float64 | in | Time step in days |
| `PFTpresent` | `(npts, nvm)` | bool | inout | Whether PFT is present at the grid cell |
| `everywhere` | `(npts, nvm)` | float64 | inout | PFT-everywhere indicator (1 = present everywhere) |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | Days elapsed since beginning of growing season |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | Biomass pools, gC m⁻² |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | Leaf-age class fractions (sum to 1 when leaves present) |
| `ind` | `(npts, nvm)` | float64 | inout | Individual density, individuals m⁻² |
| `cn_ind` | `(npts, nvm)` | float64 | inout | Crown area per individual, m² |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO₂ flux attributed to biomass prescription, gC m⁻² day⁻¹ |
| `natural` | `(nvm,)` | bool | closure | Whether PFT is a natural (non-agricultural) type |
| `is_tree` | `(nvm,)` | bool | closure | Whether PFT is a tree (vs. grass) |
| `pheno_code` | `(nvm,)` | int | closure | Phenology model code; `0` = no seasonality, non-zero = seasonal |
| `maxdia` | `(nvm,)` | float64 | closure | Maximum stem diameter per PFT |
| `bm_sapl` | `(nvm, nparts, nelements)` | float64 | closure | Sapling biomass pool values per PFT and compartment |

Shape axes:
- `npts`, `nvm` — runtime-generic (read from `veget_cov_max.shape`).
- `nparts`, `nelements` — preserved-as-source (read from `biomass.shape[2:4]`).
- `nleafages` — preserved-as-source (read from `leaf_frac.shape[2]`).

## Output ports

The 8 `INTENT(inout)` state fields re-emitted post-update (declared in
`OUTPUT_PORTS` at module level):

| Port | Shape | Updated by |
|------|-------|------------|
| `PFTpresent` | `(npts, nvm)` | Block 2: set `True` where `veget_cov_max > MIN_STOMATE` |
| `everywhere` | `(npts, nvm)` | Block 2: set `1.0` where `veget_cov_max > MIN_STOMATE` |
| `when_growthinit` | `(npts, nvm)` | Block 2: set to `LARGE_VALUE` for prescribed cells |
| `biomass` | `(npts, nvm, nparts, nelements)` | Block 2: seeded from `bm_sapl` (tree) or `bm_sapl[icarbres]` (grass) |
| `leaf_frac` | `(npts, nvm, nleafages)` | Block 2: zeroed except age-class 0 = 1.0 (cleared for seasonal trees) |
| `ind` | `(npts, nvm)` | Block 1: recomputed from pipe-model or set to `veget/cn_ind` |
| `cn_ind` | `(npts, nvm)` | Block 1: recomputed from pipe-model allometry or set to 1.0 (grass) |
| `co2_to_bm` | `(npts, nvm)` | Block 2: incremented by prescribed carbon flux |

## Key closures

Source-pinned constants from the `Closures` class (baked at the source-default
values; differential evidence holds for source-default deployment only):

| Name | Value | Meaning |
|------|-------|---------|
| `PI` | `3.141592653589793` | π (constantes_var.f90 `:216`) |
| `MIN_STOMATE` | `1.0e-8` | Near-zero threshold for biomass / cover guards (`:130`) |
| `LARGE_VALUE` | `1.0e33` | Sentinel for `when_growthinit` at first call (`:131`) |
| `PIPE_TUNE1` | `100.0` | Pipe-model coefficient: crown-area prefactor (`:819`) |
| `PIPE_TUNE2` | `40.0` | Pipe-model coefficient: stem-diameter scaling (`:821`) |
| `PIPE_TUNE3` | `0.5` | Pipe-model exponent correction (`:823`) |
| `PIPE_DENSITY` | `2.0e5` | Wood density used in pipe-model (`:827`) |
| `PIPE_TUNE_EXP_COEFF` | `1.6` | Crown-area exponent (`:831`) |
| `BM_SAPL_RESCALE` | `40.0` | Sapling biomass rescaling factor at prescription (`:1028`) |
| `ILEAF` | `0` | 0-based index: leaf compartment (Fortran `ileaf=1`) |
| `ISAPABOVE` | `1` | 0-based index: above-ground sapwood (Fortran `isapabove=2`) |
| `ISAPBELOW` | `2` | 0-based index: below-ground sapwood (Fortran `isapbelow=3`) |
| `IHEARTABOVE` | `3` | 0-based index: above-ground heartwood (Fortran `iheartabove=4`) |
| `IHEARTBELOW` | `4` | 0-based index: below-ground heartwood (Fortran `iheartbelow=5`) |
| `ICARBRES` | `7` | 0-based index: carbon-reserve compartment (Fortran `icarbres=8`) |
| `ICARBON` | `0` | 0-based index: carbon element (Fortran `icarbon=1`) |

Namelist-tunable parameters (`pipe_*`, `bm_sapl_rescale`) are baked at their
source-default literals; the candidate's differential evidence is valid only for
source-default deployments.

## Provenance and scope

Source-of-record: `SUBROUTINE prescribe` at
`source/orchidee/ORCHIDEE/src_stomate/stomate_prescribe.f90:90-346`, commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18` (anyearth monorepo HEAD).
Lifecycle helper `SUBROUTINE prescribe_clear` (`:52-54`) resets the module-scope
`SAVE` flag `firstcall_prescribe`; the JAX candidate carries no persistent state
so this is a no-op.

The JAX candidate always takes `firstcall_prescribe = True`.  The `printlev`-
gated diagnostic `WRITE` block (`:257-263`) is omitted.  Fields listed in the
original shared-state header (`age`, `lm_lastyearmax`, `npp_longterm`,
`senescence`) are not present in the JAX `Inputs` dataclass and are not written
by this kernel — the current port surface covers only the 8 `INTENT(inout)`
fields explicitly handled in the Fortran body at the pinned commit.
