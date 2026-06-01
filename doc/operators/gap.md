> **English** · [中文](../operators-zh/gap.md)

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

The implementation lives at `src/orchidee_dgvm/operators/orchidee_gap.py`.

Fortran source-of-record: `SUBROUTINE gap` @ `src_stomate/lpj_gap.f90:117-341`
@ ORCHIDEE anyearth monorepo HEAD `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

---

## Algorithm

The operator loops over PFTs `j = 1..12` (0-based; Fortran `DO j = 2, nvm`),
branching on the static `IS_TREE[j]` PFT flag at trace time.

### Tree branch (`IS_TREE[j] = True`)

**Step 1 — base mortality rate**

If `lpj_gap_const_mort = False` (default), growth-efficiency mortality is used:

1. A "lm positive" mask selects cells where `PFTpresent` and
   `lm_lastyearmax > MIN_STOMATE`.
2. Net surplus biomass is `delta_biomass = max(npp_longterm - turnover_sum, 0)`,
   where `turnover_sum` sums the long-term turnover of leaf, root, fruit,
   sapwood-above, and sapwood-below carbon compartments.
3. Growth efficiency (vigour): `vigour = delta_biomass / (lm_lastyearmax * SLA[j])`
   for lm-positive cells, else 0.
4. Availability: `availability = AVAILABILITY_FACT[j] / (1 + REF_GREFF * vigour)`.
5. Base rate: `mortality[j] = max(MIN_AVAIL, availability) * dt / ONE_YEAR`
   where `PFTpresent`; otherwise unchanged.

If `lpj_gap_const_mort = True`, the rate is simply
`mortality[j] = dt / (RESIDENCE_TIME[j] * ONE_YEAR)`.

**Step 2 — NPP-kill** (only when `ok_dgvm = True`)

Any cell where `npp_longterm[j] <= MIN_STOMATE` and `PFTpresent` is flagged
for full kill: `mortality[j] = 1.0`.

**Step 3 — cold-stress mortality** (only when `ok_dgvm = True` and
`TMIN_CRIT[j] != UNDEF`)

When `t2m_min_daily < TMIN_CRIT[j]`, additional mortality is added:
`mortality[j] = min(1, COLDNESS_MORT * (TMIN_CRIT[j] - t2m_min_daily) + mortality[j])`.

**Step 4 — spring-frost mortality** (only when `ok_dgvm = True`,
`LEAF_TAB[j] == 1`, and `PHENO_TYPE[j] == 2`)

For cells in an active spring period (`0 < Tmin_spring_time[j] < SPRING_DAYS_MAX + 1`)
and below the frost threshold (`t2m_min_daily < FROST_DAMAGE_LIMIT`):
`mortality[j] = min(1, 0.01 * (FROST_DAMAGE_LIMIT - t2m_min_daily) * Tmin_spring_time[j] / SPRING_DAYS_MAX + mortality[j])`.

**Step 5 — biomass and individual-density update**

Lost biomass `dmort = mortality[j] * biomass[j, :, :]` is added to
`bm_to_litter[j]` and subtracted from `biomass[j]` for all present cells.
When `ok_dgvm = True`, individual density is scaled: `ind[j] *= (1 - mortality[j])`.

### Grass branch (`IS_TREE[j] = False`)

Active only when `ok_dgvm = False` and `lpj_gap_const_mort = False`.
Any grass PFT cell where `npp_longterm[j] <= NPP_LONGTERM_INIT` and `PFTpresent`
receives full kill (`mortality[j] = 1.0`); the biomass flux is then applied as above.

### Final normalisation

After the PFT loop, accumulated mortality rates are divided by `dt`:
`mortality = mortality / dt`.

---

## JIT entry point

```python
JITTED_OP = jax.jit(
    gap,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i"),
)
```

`probe_id` is trace-only (discarded by the numeric body). The two mode flags
are **static** because they select Python `if` branches that change the
computation graph structure; each distinct `(ok_dgvm_i, lpj_gap_const_mort_i)`
pair produces a separately compiled XLA program.

| Static kwarg | Type | Default | Effect |
|:--|:--|:--|:--|
| `ok_dgvm_i` | `int` | `1` | `1` — enables NPP-kill, cold-stress, spring-frost, and `ind` decay (tree branch); `0` — disables all DGVM-only sub-blocks and opens the grass branch |
| `lpj_gap_const_mort_i` | `int` | `0` | `0` — growth-efficiency mortality formula; `1` — constant `dt/(residence_time * ONE_YEAR)` for tree PFTs |

Four distinct compiled modes:

| `ok_dgvm_i` | `lpj_gap_const_mort_i` | behaviour |
|:-:|:-:|:--|
| 1 | 0 | DGVM tree branch — growth-efficiency mortality (default) |
| 1 | 1 | DGVM tree branch — constant residence-time mortality |
| 0 | 0 | Non-DGVM — grass branch active, growth-efficiency |
| 0 | 1 | Non-DGVM — constant mortality, grass branch suppressed |

---

## Inputs

| Field | Shape | dtype | Intent | Description |
|:--|:--|:--|:--|:--|
| `dt` | `()` | f64 | in | Timestep length (seconds) |
| `npp_longterm` | `(npts, nvm)` | f64 | in | Long-term mean NPP per PFT |
| `turnover_longterm` | `(npts, nvm, nparts, nelements)` | f64 | in | Long-term mean biomass turnover per compartment |
| `lm_lastyearmax` | `(npts, nvm)` | f64 | in | Maximum leaf mass of the previous year |
| `PFTpresent` | `(npts, nvm)` | bool | in | Whether the PFT is present in the cell |
| `t2m_min_daily` | `(npts,)` | f64 | in | Daily minimum 2 m air temperature (K) |
| `Tmin_spring_time` | `(npts, nvm)` | f64 | in | Days since spring cold period started |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | Per-compartment biomass carbon |
| `ind` | `(npts, nvm)` | f64 | inout | Individual density |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | Biomass flux to litter |

`nparts = 8`, `nelements = 1`, `nvm = 13` are pinned at trace time.
`npts` is runtime-generic (read from `.shape[0]`).

---

## Outputs

The operator returns an `Outputs` dataclass; the shared-state write ports are
also listed in `OUTPUT_PORTS`:

| Port | Shape | dtype | Intent | Description |
|:--|:--|:--|:--|:--|
| `mortality` | `(npts, nvm)` | f64 | out | Gap mortality rate (day⁻¹) |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | Biomass after mortality removal |
| `ind` | `(npts, nvm)` | f64 | inout | Individual density after mortality reduction |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | Cumulative biomass flux to litter |

---

## Key constants (Closures)

| Name | Value | Source | Meaning |
|:--|:--|:--|:--|
| `NVM` | 13 | `pft_parameters_var.f90:37` | Number of PFTs (nvm axis, pinned) |
| `NPARTS` | 8 | `constantes_var.f90:161` | Number of biomass compartments (nparts axis, pinned) |
| `NELEMENTS` | 1 | `constantes_var.f90:185` | Number of chemical elements tracked (pinned) |
| `MIN_STOMATE` | 1.0e-8 | `constantes_var.f90` | Near-zero guard; below this, NPP or leaf mass is treated as effectively zero |
| `REF_GREFF` | 0.035 | `constantes_var.f90` | Reference growth efficiency used in the availability denominator |
| `MIN_AVAIL` | 0.01 | `constantes_var.f90` | Minimum availability (floor on base mortality rate) |
| `NPP_LONGTERM_INIT` | 10.0 | `constantes_var.f90` | NPP threshold for grass full-kill in non-DGVM mode |
| `COLDNESS_MORT` | 0.04 | `constantes_var.f90` | Rate at which cold stress adds to mortality (per K below TMIN_CRIT) |
| `ONE_YEAR` | 365.0 | `constantes_var.f90` | Days per year, used to convert daily rates |
| `SPRING_DAYS_MAX` | 40.0 | `constantes_var.f90` | Maximum spring period length (days) |
| `FROST_DAMAGE_LIMIT` | 270.15 K (−3 °C) | `constantes_var.f90` | Temperature below which spring-frost mortality is triggered |
| `UNDEF` | −9999.0 | `constantes_var.f90` | Sentinel for "undefined" PFT parameter entries |

Biomass compartment index constants (`ILEAF=0`, `ISAPABOVE=1`, `ISAPBELOW=2`,
`IHEARTABOVE=3`, `IHEARTBELOW=4`, `IROOT=5`, `IFRUIT=6`, `ICARBRES=7`,
`ICARBON=0`) are 0-based JAX translations of Fortran 1-based indices.

---

## Shape-axis encoding

| Axis | Extent | Treatment |
|:--|:--|:--|
| `npts` | runtime | Read from `.shape[0]` at trace time; all cell operations are fully vectorized over this axis |
| `nvm` | 13 (pinned) | Unrolled at trace time via `for j in range(1, nvm)` with static `IS_TREE[j]` dispatch |
| `nparts` | 8 (pinned) | Compile-time constant; sliced by named index constants |
| `nelements` | 1 (pinned) | Compile-time constant; only element 0 (`ICARBON`) is accessed |

Pattern composition: `gap = D2 ∘ A5 ∘ B3`
- **D2**: scalar mode-flag dispatch (`ok_dgvm`, `lpj_gap_const_mort`) — two flags, four compiled modes.
- **A5**: per-PFT columnwise-independent arithmetic, static-unrolled over NVM.
- **B3**: cell-iid arithmetic over the npts cell axis (whole-array WHERE blocks).

---

## Numerical notes

Appropriate tolerance for gap outputs: `atol=1e-10, rtol=1e-8` (slightly
looser than simpler operators because `mortality` is a multi-step product and
`biomass`/`bm_to_litter` accumulate more floating-point operations).

Division by zero is guarded via `_safe_div(x)` which substitutes 1 wherever
`|x| == 0`, preventing `NaN` propagation in the vigour calculation when
`lm_lastyearmax` is near zero.
