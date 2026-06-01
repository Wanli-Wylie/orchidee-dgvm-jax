> **English** · [中文](../operators-zh/light.md)

# light — canopy light competition and mortality thinning

`light` implements LPJ-style canopy light competition within ORCHIDEE STOMATE.
For each grid cell it computes fractional plant cover (`fpc_nat`) for each PFT,
identifies individuals suppressed by the dominant canopy, routes their biomass
to the litter pool (`bm_to_litter`), and decrements individual density (`ind`)
accordingly. It sits at position 4 in the vegetation-dynamics sequence:
fire → kill → gap → **light** → establish → crown → cover.

**Fortran source-of-record:**
`SUBROUTINE light` @ `src_stomate/lpj_light.f90:198-572`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

---

## What it computes

The operator has two arms selected statically by `ok_dgvm_i`.

### DGVM arm (`ok_dgvm_i=1`, `lpj_light.f90:198–339`)

1. **Natural-land fraction** — `fracnat` is computed per cell as
   `1 − Σ veget_cov_max` summed over agricultural (non-natural, non-bare-ground)
   PFTs.

2. **FPC per natural PFT** — `fpc_nat[:,j] = cn_ind[:,j] * ind[:,j] / fracnat`
   for each natural PFT `j≥1`; bare-ground PFT-0 is pinned to `fpc_nat=1`.
   Cells where `fracnat < MIN_STOMATE` receive `fpc_nat=0`.

3. **Dense-canopy test** — `sumfpc = Σ fpc_nat[:,1:]`.  A cell is "dense"
   (`dense_mask`) when `sumfpc > FPC_CRIT` (0.95).

4. **Tree survival** — for dense cells where `sumfpc_wood ≥ FPC_CRIT`:
   each tree PFT's survival fraction is
   `survive = 1 − min((fpc_nat − wood_excess × Δfpc / sumdelta_fpc_wood) / fpc_nat, 1)`
   where `wood_excess = sumfpc_wood − FPC_CRIT` and `Δfpc = max(fpc_nat −
   maxfpc_lastyear, 0)`.  A tree PFT is only thinned when it is also
   `PFTpresent`, `fpc_nat > MIN_STOMATE`, and `sumdelta_fpc_wood > MIN_STOMATE`.

5. **Grass survival** — for dense cells where
   `sumfpc_grass ≥ 1 − min(FPC_CRIT, sumfpc_wood)`:
   `survive = 1 − grass_excess × fpc_nat / sumfpc_grass`
   where `grass_excess = sumfpc_grass − 1 + min(FPC_CRIT, sumfpc_wood)`.

6. **State update** — where a PFT is thinned:
   `bm_to_litter += biomass × (1 − survive)`,
   `biomass       ×= survive`,
   `ind           ×= survive`.
   Light-death rate: `light_death = (1 − survive) / dt`.

7. **`veget_lastlight` recompute** (`lpj_light.f90:485–520`) — for each natural
   PFT `j≥1` the LAI-extinction product is computed from last-year leaf mass:
   `extinction = 1 − exp(−lm_lastyearmax[:,j] × sla[j] × ext_coeff[j])`.
   For trees: `vll = cn_ind × ind × max(extinction, MIN_COVER)`.
   For grasses: `vll = cn_ind × ind × extinction`.
   When `lai[:,j] == VAL_EXP` (sentinel for "no lai computed"):
   `vll = cn_ind × ind` in both cases.
   Non-natural PFTs: `veget_lastlight[:,j] = 0`.

### Non-DGVM arm (`ok_dgvm_i=0`, `lpj_light.f90:340–373`)

For each natural PFT `j≥1`:

1. `lai_ind = sla[j] × lm_lastyearmax[:,j] / (ind[:,j] × cn_ind[:,j])`
   (zero where `ind×cn_ind ≤ MIN_STOMATE`).
2. `fpc_nat_j = cn_ind[:,j] × ind[:,j] × max(1 − exp(−ext_coeff[j] × lai_ind), MIN_COVER)`.
3. Where `fpc_nat_j > fpc_max[:,j]`:
   `light_death = min(1, 1 − fpc_max[:,j] / fpc_nat_j)`.
4. `bm_to_litter[:,j] += light_death × biomass[:,j]`,
   `biomass[:,j]       −= light_death × biomass[:,j]`,
   `ind[:,j]           −= light_death × ind[:,j]`.
5. `light_death /= dt` (applied globally after the PFT loop).

`veget_lastlight` is **not** updated in the non-DGVM arm (the update is
inside the `ok_dgvm=.TRUE.` block only).

---

## JIT entry point and mode flags

```python
JITTED_OP = jax.jit(light, static_argnames=("probe_id", "ok_dgvm_i"))
```

| Keyword arg | Type | Default | What it gates |
|-------------|------|---------|---------------|
| `ok_dgvm_i` | `int` (0 or 1) | `1` | Selects full DGVM individual-based canopy thinning (`≠0`) vs. static-vegetation / agricultural cover-fraction adjustment (`0`). Because the two arms have structurally different per-PFT predicates, this is a **Python-level branch** — the JAX graph differs between the two traces. |
| `probe_id` | `str` | `""` | Trace-only label; consumed immediately (`del probe_id`) and has no numeric effect. |

Both static args are listed in `static_argnames`; changing either produces a
new compiled kernel.

---

## Pattern composition

```
light = D2 ∘ D1 ∘ A5 ∘ R1
```

| Layer | Role |
|-------|------|
| D2 | Scalar mode-flag dispatch on `ok_dgvm`; Python-branched, not `lax.cond`. |
| D1 | Per-PFT `natural` / `is_tree` predicates; compile-time-gated unrolls over the 13-PFT NVM static axis. |
| A5 | Per-(cell, PFT) columnwise dense-canopy survive arithmetic; vectorized over cells. |
| R1 | Per-cell reductions — `sumfpc`, `sumfpc_wood`, `sumdelta_fpc_wood`, `sumfpc_grass` — via `jnp.where`-gated `jnp.sum`. |

---

## Shape-axis encoding

| Axis | Symbol | Size | How resolved |
|------|--------|------|--------------|
| Grid cells | `npts` | runtime | Read from `ind.shape[0]` at trace time |
| PFTs | `nvm` | **pinned = 13** | `Closures.NVM=13`; per-PFT tables are statically unrolled over `range(NVM)` |
| Biomass parts | `nparts` | preserved-as-source | Read from `biomass.shape[2]` |
| Elements | `nelements` | preserved-as-source | Read from `biomass.shape[3]` |

---

## Inputs

| Field | Shape | dtype | Intent | Description |
|-------|-------|-------|--------|-------------|
| `dt` | `()` | float64 | in | Time step (days) |
| `veget_cov_max` | `(npts, nvm)` | float64 | in | Maximum vegetated cover fraction per PFT |
| `fpc_max` | `(npts, nvm)` | float64 | in | Maximum FPC per PFT (non-DGVM arm only) |
| `PFTpresent` | `(npts, nvm)` | bool | in | PFT-presence mask |
| `cn_ind` | `(npts, nvm)` | float64 | in | Crown area per individual (m²) |
| `lai` | `(npts, nvm)` | float64 | in | Leaf area index (used as sentinel-check only in DGVM arm) |
| `maxfpc_lastyear` | `(npts, nvm)` | float64 | in | Maximum FPC from the previous year |
| `lm_lastyearmax` | `(npts, nvm)` | float64 | in | Last-year maximum leaf mass (gC m⁻²) |
| `ind` | `(npts, nvm)` | float64 | inout | Number of individuals (m⁻²); decremented by thinning |
| `biomass` | `(npts, nvm, nparts, nelements)` | float64 | inout | Carbon biomass by pool and element (gC m⁻²) |
| `veget_lastlight` | `(npts, nvm)` | float64 | inout | Vegetation cover fraction at last light-competition call; recomputed in DGVM arm |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | float64 | inout | Biomass flux to litter (gC m⁻² d⁻¹ × dt accumulator) |
| `mortality` | `(npts, nvm)` | float64 | inout | Mortality rate — **declared INTENT(inout) but body never writes to it** |
| `natural` | `(nvm,)` | bool | in (closure) | Per-PFT natural flag (`pft_parameters_var.f90:76`) |
| `is_tree` | `(nvm,)` | bool | in (closure) | Per-PFT tree/grass flag (`pft_parameters_var.f90:61`) |
| `sla` | `(nvm,)` | float64 | in (closure) | Specific leaf area (`pft_parameters_var.f90:114`) |
| `ext_coeff` | `(nvm,)` | float64 | in (closure) | Light extinction coefficient (`pft_parameters_var.f90:299`) |

---

## Output ports

The five INTENT(inout) ports are re-emitted in the `Outputs` dataclass.

| Port | Shape | Written by | Notes |
|------|-------|-----------|-------|
| `ind` | `(npts, nvm)` | Both arms | Decremented where thinning occurs |
| `biomass` | `(npts, nvm, nparts, nelements)` | Both arms | Reduced by `1 − survive` for thinned PFTs |
| `veget_lastlight` | `(npts, nvm)` | DGVM arm only | Recomputed from `lm_lastyearmax`, `sla`, `ext_coeff` |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | Both arms | Accumulated thinned biomass |
| `mortality` | `(npts, nvm)` | **Never** | No-op pass-through; emitted for equivalence-loop invariance checking |

---

## Key closures

All values are pinned to `src_stomate/lpj_light.f90` @ commit `79e97066...`
via `constantes_var.f90` or `pft_parameters_var.f90`.

| Name | Value | Meaning |
|------|-------|---------|
| `NVM` | `13` | Number of PFTs (static axis, `pft_parameters_var.f90:37`) |
| `IBARE_SECHIBA` | `0` | Python index of the bare-ground PFT (Fortran `ibare_sechiba=1`) |
| `MIN_STOMATE` | `1.0e-8` | Near-zero guard for denominators and FPC (`constantes_var.f90:130`) |
| `MIN_COVER` | `0.05` | Minimum fractional cover floor for extinction clamp (`constantes_var.f90:743`) |
| `FPC_CRIT` | `0.95` | Dense-canopy FPC threshold triggering thinning (`constantes_var.f90:813`) |
| `VAL_EXP` | `999999.0` | Sentinel value for "LAI not yet computed" (`constantes_var.f90:123`) |
| `ZERO` | `0.0` | Source-named zero (`constantes_var.f90:218`) |
| `UN` | `1.0` | Source-named one (`constantes_var.f90:220`) |

---

## Scope caveats

- `light_death` is computed internally but is **not** an output port; it is
  used only to update `bm_to_litter`, `biomass`, and `ind` within the operator.
- `mortality` is carried through unchanged; the body never writes to it.
  It is emitted so the equivalence loop can verify the no-op invariance
  (`OUTPUT_PORTS` declaration, `orchidee_light.py:50–52`).
- The non-DGVM arm does **not** update `veget_lastlight`; it returns the
  entry value unchanged.
- Float64 accumulation: FPC reductions (`fpc_nat`, `sumfpc_*`) accumulate
  over the PFT loop; appropriate cross-implementation tolerance is
  atol=1e-10, rtol=1e-7.
