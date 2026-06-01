> **English** · [中文](../operators-zh/pftinout.md)

# pftinout — PFT establishment and removal with biomass initialisation

`pftinout` manages the entry and exit of plant functional types (PFTs) at each
grid point across one timestep `dt`. It is a STOMATE operator in the DGVM
vegetation-dynamics sequence. The implementation lives at
`src/orchidee_dgvm/operators/orchidee_pftinout.py`, which re-implements
`SUBROUTINE pftinout` at `src_stomate/lpj_pftinout.f90:128-485` of the
ORCHIDEE source-of-record commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

**Chain status.** pftinout is present in the library but not currently wired
into the active chain.

## What the operator computes

The kernel executes five logically distinct passes in order:

1. **Availability (section 2, `:203-235`).** Computes `fracnat` — the fraction
   of the grid cell not covered by agricultural PFTs — then sums the woody
   foliar projected cover (FPC) of all natural-tree PFTs to obtain
   `sumfrac_wood`. From that:
   ```
   avail_grass = max(1 − sumfrac_wood, MIN_AVAIL)
   avail_tree  = max(FPC_CRIT − sumfrac_wood, MIN_AVAIL)
   ```
   The FPC term uses a Beer–Lambert extinction: `cn_ind * ind / fracnat *
   (1 − exp(−lm_lastyearmax * sla * ext_coeff))`.

2. **RIP_time increment (section 3, `:237-239`).** Advances the
   "time-since-last-elimination" counter by `dt / ONE_YEAR` for every PFT at
   every point.

3. **Agricultural PFT initialisation (section 4, `:241-281`).** For any
   non-natural, non-tree PFT that has positive `veget_cov_max` but is not yet
   present (`~PFTpresent`), the kernel prescribes a full sapling-biomass
   initialisation: sets `biomass` from `bm_sapl` scaled by
   `ind / veget_cov_max`, marks `PFTpresent = True`, sets `everywhere = 1`,
   clears `senescence` and `age`, and adds the injected carbon to `co2_to_bm`.

4. **Elimination (section 5, `:283-302`).** For natural PFTs that are present
   but whose long-term climate adaptation score has dropped below
   `ADAPTED_CRIT = 1 − 1/e`, sets `ind = 0`. (`PFTpresent` is not cleared
   here; it propagates from residual `ind`.)

5. **Introduction (section 6, `:304-471`).** For natural PFTs not yet present,
   introduction requires all of: `adapted > ADAPTED_CRIT`,
   `regenerate > REGENERATE_CRIT = 1/e`, `RIP_time >= RIP_TIME_MIN = 1.25 yr`,
   and — when `need_adjacent` is set — at least one cardinal neighbour whose
   `everywhere >= 1 − MIN_STOMATE`. The neighbour test uses a C4
   stencil over Fortran cardinal slots 1, 3, 5, 7 (0-based: 0, 2, 4, 6).

   On introduction, the kernel:
   - Sets `PFTpresent = True`, clears `senescence`.
   - Seeds `ind` from `IND_0 * (dt / ONE_YEAR) * avail` (tree or grass
     availability depending on `IS_TREE`).
   - Initialises `biomass` (carbon element only) from `bm_sapl` scaled by
     `ind / veget_cov_max`; adds cost to `co2_to_bm`.
   - Sets `when_growthinit = LARGE_VALUE`, `age = 0`, `leaf_frac[:, :, 0] = 1`.
   - Seeds `npp_longterm = NPP_LONGTERM_INIT = 10 gC m⁻² yr⁻¹`.
   - Sets `lm_lastyearmax = bm_sapl_leaf * ind`.
   - Sets `everywhere` via a `lax.cond` dispatch on `treat_expansion_i`:
     - `treat_expansion_i != 0` → `everywhere = EVERYWHERE_INIT = 0.05`
     - `treat_expansion_i == 0` → `everywhere = 1.0`

6. **Adjacency flag (section 7, `:473-481`).** Clears `need_adjacent` for any
   PFT that is now present.

## Pattern composition

```
pftinout = D2 ∘ D1 ∘ C4 ∘ A5
```

- **D2** — scalar `treat_expansion` mode-flag dispatch via `lax.cond` over a
  traced integer; one compiled body covers both arms.
- **D1** — per-cell / per-PFT data predicates (`natural[j]`, `is_tree[j]`,
  `PFTpresent`, `need_adjacent`) realised as `jnp.where`.
- **C4** — neighbour-table stencil (`neighbours[i, k]` indexed reads of
  `everywhere`) via `jnp.take` with gather-then-mask.
- **A5** — per-PFT columnwise arithmetic broadcast over `(npts, nvm)` axes.

## Jitted entry point

```python
JITTED_OP = jax.jit(pftinout, static_argnames=("firstcall_i", "probe_id"))
```

The callable signature is:

```python
def pftinout(
    inputs: Inputs,
    *,
    treat_expansion_i: int = 0,   # TRACED — lax.cond dispatch, default 0
    firstcall_i: int = 0,         # STATIC — trace token, no numerical effect
    probe_id: str = "",           # STATIC — trace token, no numerical effect
) -> Outputs:
```

| Flag | Static? | Default | Effect |
|------|---------|---------|--------|
| `treat_expansion_i` | No (traced) | `0` | `0` → `everywhere = 1.0` on introduction; `!= 0` → `everywhere = EVERYWHERE_INIT = 0.05` |
| `firstcall_i` | Yes | `0` | Trace-time token only; discarded in the body (`_ = firstcall_i`) |
| `probe_id` | Yes | `""` | Trace-time token only; discarded in the body (`_ = probe_id`) |

## Input ports

| Field | Shape | dtype | Intent | Description |
|-------|-------|-------|--------|-------------|
| `dt` | scalar | float64 | in | Timestep length (days) |
| `adapted` | `(npts, nvm)` | float64 | in | Long-term climate adaptation score [0, 1] |
| `regenerate` | `(npts, nvm)` | float64 | in | Regeneration score [0, 1] |
| `neighbours` | `(npts, NbNeighb)` | int32 | in | Neighbour grid-cell 1-based indices (8-slot Moore neighbourhood) |
| `cn_ind` | `(npts, nvm)` | float64 | in | Crown area per individual (m²) |
| `veget_cov_max` | `(npts, nvm)` | float64 | inout | Maximum fractional vegetation cover |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | Biomass per PFT by plant part and element (gC m⁻²) |
| `ind` | `(npts, nvm)` | float64 | inout | Individual density (m⁻²) |
| `age` | `(npts, nvm)` | float64 | inout | Mean PFT age (yr) |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | inout | Fraction of leaves in each leaf-age class |
| `npp_longterm` | `(npts, nvm)` | float64 | inout | Long-term mean NPP (gC m⁻² yr⁻¹) |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | inout | Maximum leaf mass of last year (gC m⁻²) |
| `senescence` | `(npts, nvm)` | bool | inout | Senescence flag |
| `PFTpresent` | `(npts, nvm)` | bool | inout | Whether PFT is currently present |
| `everywhere` | `(npts, nvm)` | float64 | inout | Fraction of natural area with the PFT present [0, 1] |
| `when_growthinit` | `(npts, nvm)` | float64 | inout | Time since last growth initiation (days) |
| `need_adjacent` | `(npts, nvm)` | bool | inout | Whether PFT requires an adjacent seed source |
| `RIP_time` | `(npts, nvm)` | float64 | inout | Time since last elimination (yr) |
| `co2_to_bm` | `(npts, nvm)` | float64 | inout | CO₂ flux attributed to biomass initialisation (gC m⁻² day⁻¹) |

Axis extents: `nvm=13`, `nparts=8`, `nelements=1`, `nleafages=4`, `NbNeighb=8`.

## Output ports

`OUTPUT_PORTS` (source-order):

| Port | Shape | dtype | Description |
|------|-------|-------|-------------|
| `avail_tree` | `(npts,)` | float64 | Space available for tree establishment |
| `avail_grass` | `(npts,)` | float64 | Space available for grass establishment |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | Updated biomass |
| `ind` | `(npts, nvm)` | float64 | Updated individual density |
| `age` | `(npts, nvm)` | float64 | Updated mean age |
| `leaf_frac` | `(npts, nvm, nleafages)` | float64 | Updated leaf-age fractions |
| `npp_longterm` | `(npts, nvm)` | float64 | Updated long-term NPP |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | Updated last-year max leaf mass |
| `senescence` | `(npts, nvm)` | bool | Updated senescence flag |
| `PFTpresent` | `(npts, nvm)` | bool | Updated presence flag |
| `everywhere` | `(npts, nvm)` | float64 | Updated spatial spread fraction |
| `when_growthinit` | `(npts, nvm)` | float64 | Updated growth-initiation timer |
| `need_adjacent` | `(npts, nvm)` | bool | Updated adjacency requirement flag |
| `RIP_time` | `(npts, nvm)` | float64 | Updated time-since-elimination |
| `co2_to_bm` | `(npts, nvm)` | float64 | Updated CO₂-to-biomass flux |
| `veget_cov_max` | `(npts, nvm)` | float64 | Passed through unchanged |

## Key closure constants

| Constant | Value | Source | Meaning |
|----------|-------|--------|---------|
| `NVM` | 13 | `pft_parameters_var.f90:37` | Number of PFTs |
| `NPARTS` | 8 | `constantes_var.f90:161` | Biomass compartments (leaf, sap_above, sap_below, heart_above, heart_below, root, fruit, carbres) |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | Tracked biogeochemical elements (carbon only) |
| `NLEAFAGES` | 4 | `constantes_var.f90:150` | Leaf-age classes |
| `MIN_STOMATE` | 1.0e-8 | `constantes_var.f90` | Near-zero guard used throughout |
| `ADAPTED_CRIT` | `1 − 1/e ≈ 0.6321` | `lpj_pftinout.f90` | Adaptation threshold for elimination/introduction |
| `REGENERATE_CRIT` | `1/e ≈ 0.3679` | `lpj_pftinout.f90` | Regeneration threshold for introduction |
| `FPC_CRIT` | 0.95 | `:840` | Maximum tolerated total woody FPC |
| `MIN_AVAIL` | 0.01 | `:754` | Minimum availability floor |
| `IND_0` | 0.02 | `:756` | Sapling individual density at introduction (m⁻²) |
| `RIP_TIME_MIN` | 1.25 | `:760` | Minimum recovery time before re-introduction (yr) |
| `NPP_LONGTERM_INIT` | 10.0 | `:762` | NPP seed value on introduction (gC m⁻² yr⁻¹) |
| `EVERYWHERE_INIT` | 0.05 | `:764` | `everywhere` seed when treat_expansion is active |
| `ONE_YEAR` | 365.0 | — | Days per year (no-leap calendar) |
| `LARGE_VALUE` | 1.0e33 | — | Sentinel for `when_growthinit` on introduction |

## Shape-axis encoding

| Axis | Status | Value |
|------|--------|-------|
| `npts` | Runtime-generic | read from `.shape[0]` at trace time |
| `nvm` | Pinned | 13 (`Closures.NVM`) |
| `nleafages` | Pinned | 4 (`Closures.NLEAFAGES`) |
| `nparts` | Pinned | 8 (`Closures.NPARTS`) |
| `nelements` | Pinned | 1 (`Closures.NELEMENTS`) |
| `NbNeighb` | Pinned | 8 (source aborts if ≠ 8); only cardinal slots 0,2,4,6 are read |

## Fortran provenance

`SUBROUTINE pftinout` @ `src_stomate/lpj_pftinout.f90:128-485`,
ORCHIDEE source-of-record commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.
Sapling-init arithmetic: `stomate_data.f90:252-312`.
