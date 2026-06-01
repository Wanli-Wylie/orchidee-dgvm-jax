> **English** · [中文](../operators-zh/kill.md)

# kill — apply fire- and stress-driven PFT mortality

`kill` is the second operator in the ORCHIDEE STOMATE DGVM vegetation-dynamics
sequence (fire → kill → gap → light → establish → crown → cover). It operates
on the output pools left by `fire` and removes individuals whose survival
criteria are not met: it zeros out or reduces biomass for killed PFTs,
transfers their mass to `bm_to_litter`, resets demographic bookkeeping
(`ind`, `age`, `cn_ind`, `RIP_time`, leaf state), and — under the static
(non-DGVM) branch — overwrites `npp_longterm` for grass PFTs.

Fortran source-of-record: `SUBROUTINE kill` @ `src_stomate/lpj_kill.f90:63–262`,
ORCHIDEE anyearth monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The JAX implementation lives at
`src/orchidee_dgvm/operators/orchidee_kill.py`.

## Algorithm

The operator iterates over all **natural** PFTs (indices `j = 1 … NVM-1`;
non-natural PFTs are skipped at trace time by a static `continue`). For each
natural PFT the following substeps execute across all `npts` grid cells in
parallel:

**§1.1 — kill predicate (DGVM branch)** (`lpj_kill.f90:131–137`).
A cell is flagged `killed_dgvm` when `PFTpresent` is true **and** either
individual density `ind < MIN_STOMATE` or last-year maximum leaf mass
`lm_lastyearmax < MIN_STOMATE`.

**§1.2.1 — kill predicate (static / STOMATE-no-DGVM branch)** (`lpj_kill.f90:144–147`).
A cell is flagged `killed_static` when `PFTpresent` is true **and** any of:
reserve carbon pool `biomass[ICARBRES, ICARBON] ≤ 0`, root carbon
`biomass[IROOT, ICARBON] < −MIN_STOMATE`, or leaf carbon
`biomass[ILEAF, ICARBON] < −MIN_STOMATE`; additionally `ind > 0` must hold.

**D2 mode dispatch.** `was_killed = where(ok_dgvm, killed_dgvm, killed_static)`.
`ok_dgvm` is the sole switch that selects which predicate is active.

**§1.2.2 — grass NPP longterm overwrite** (`lpj_kill.f90:154–160`).
Applied only to non-tree PFTs. When `was_killed & ~lpj_gap_const_mort & ~ok_dgvm`,
`npp_longterm` for the cell is overwritten with the literal constant
`NPP_KILL_GRASS = 500.0`.

**§1.3 — biomass bookkeeping** (`lpj_kill.f90:167–195`).
For every killed cell the entire biomass slice `biomass[:, j, :, :]` is added
to `bm_to_litter[:, j, :, :]`, then `biomass[:, j, :, :]` is zeroed.

**§1.4 — DGVM-only state updates** (`lpj_kill.f90:199–210`).
Gated by `was_killed & ok_dgvm`: clears `PFTpresent`, zeros `veget_cov_max`,
zeros `RIP_time`.

**§1.5 — vegetation characteristic reset** (`lpj_kill.f90:214–232`).
Applied for all killed cells (both branches): zeros `ind`, `cn_ind`, `age`,
`everywhere`; sets `senescence` to `False`; sets `when_growthinit` to
`LARGE_VALUE = 1.0e33`.

**§1.6 — leaf age reset** (`lpj_kill.f90:235–244`).
For all killed cells: zeros the full `leaf_age[:, j, :]` and
`leaf_frac[:, j, :]` slices (all `nleafages` classes).

**§1.7 — diagnostic WRITE** — present in the Fortran source but omitted; no
numeric output.

## JIT entry point

```python
JITTED_OP = jax.jit(kill, static_argnames=("probe_id",))
```

`probe_id` is a trace-only string (static); it is not consumed by the numeric
body.

The two mode flags are **traced** (not static): they are passed as `int` keyword
arguments and coerced to 0-d booleans inside the body via
`jnp.asarray(flag_i) != 0`. Distinct `(ok_dgvm_i, lpj_gap_const_mort_i)` values
produce distinct XLA computations that share a single compiled entry point.

| flag | type | default | gates |
|:--|:--|:--:|:--|
| `ok_dgvm_i` | `int` | `1` | selects DGVM kill predicate (`killed_dgvm`) vs. static kill predicate (`killed_static`); also gates §1.4 DGVM-only state updates |
| `lpj_gap_const_mort_i` | `int` | `0` | when `1`, suppresses the grass NPP longterm overwrite in §1.2.2 (constant residence-time mortality variant) |

Four mode combinations exercise the two branch axes:

| `ok_dgvm_i` | `lpj_gap_const_mort_i` | behaviour |
|:-:|:-:|:--|
| 1 | 0 | DGVM kill — growth-efficiency mortality, no const-mort |
| 1 | 1 | DGVM kill — constant residence-time mortality |
| 0 | 0 | static kill + grass NPP longterm overwrite |
| 0 | 1 | static kill — `lpj_gap_const_mort` suppresses NPP overwrite |

## Inputs

One pure INTENT(in) field and 14 INTENT(inout) fields. All arrays are
float64 unless noted.

| field | shape | dtype | intent | description |
|:--|:--|:--|:--|:--|
| `lm_lastyearmax` | `(npts, nvm)` | f64 | in | last-year maximum leaf-mass per individual (g C m⁻²); used only in the DGVM kill predicate |
| `senescence` | `(npts, nvm)` | bool | inout | senescence flag per PFT |
| `PFTpresent` | `(npts, nvm)` | bool | inout | PFT-present flag; cleared for killed PFTs under `ok_dgvm` |
| `cn_ind` | `(npts, nvm)` | f64 | inout | crown area per individual (m² ind⁻¹); zeroed on kill |
| `ind` | `(npts, nvm)` | f64 | inout | individual density (ind m⁻²); zeroed on kill |
| `RIP_time` | `(npts, nvm)` | f64 | inout | time since last disturbance (yr); zeroed under `ok_dgvm` on kill |
| `age` | `(npts, nvm)` | f64 | inout | mean stand age (yr); zeroed on kill |
| `when_growthinit` | `(npts, nvm)` | f64 | inout | time since last growth initiation (yr); set to `LARGE_VALUE` on kill |
| `everywhere` | `(npts, nvm)` | f64 | inout | fractional seed availability (0–1); zeroed on kill |
| `veget_cov_max` | `(npts, nvm)` | f64 | inout | maximum vegetation cover fraction; zeroed under `ok_dgvm` on kill |
| `npp_longterm` | `(npts, nvm)` | f64 | inout | long-term mean NPP (g C m⁻² yr⁻¹); overwritten to `NPP_KILL_GRASS` for killed grasses in static branch |
| `leaf_age` | `(npts, nvm, nleafages)` | f64 | inout | age of each leaf-age class (d); zeroed on kill |
| `leaf_frac` | `(npts, nvm, nleafages)` | f64 | inout | fraction of leaves in each age class; zeroed on kill |
| `biomass` | `(npts, nvm, nparts, nelements)` | f64 | inout | biomass per compartment and element (g C m⁻²); zeroed on kill, transferred to `bm_to_litter` |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | f64 | inout | biomass flux to litter (g C m⁻² d⁻¹); incremented by killed biomass |

## Output ports

The 14 INTENT(inout) ports are re-emitted as the `Outputs` pytree in the same
order as `OUTPUT_PORTS`. The single INTENT(in) field (`lm_lastyearmax`) is not
re-emitted.

| port | rank | written by |
|:--|:--:|:--|
| `senescence` | 2 | §1.5 — cleared to `False` for killed cells |
| `PFTpresent` | 2 | §1.4 — cleared under `ok_dgvm` for killed cells |
| `cn_ind` | 2 | §1.5 — zeroed for killed cells |
| `ind` | 2 | §1.5 — zeroed for killed cells |
| `RIP_time` | 2 | §1.4 — zeroed under `ok_dgvm` for killed cells |
| `age` | 2 | §1.5 — zeroed for killed cells |
| `when_growthinit` | 2 | §1.5 — set to `LARGE_VALUE` for killed cells |
| `everywhere` | 2 | §1.5 — zeroed for killed cells |
| `veget_cov_max` | 2 | §1.4 — zeroed under `ok_dgvm` for killed cells |
| `npp_longterm` | 2 | §1.2.2 — overwritten to `NPP_KILL_GRASS` for killed grasses (static branch only) |
| `leaf_age` | 3 | §1.6 — zeroed for killed cells |
| `leaf_frac` | 3 | §1.6 — zeroed for killed cells |
| `biomass` | 4 | §1.3 — zeroed for killed cells |
| `bm_to_litter` | 4 | §1.3 — incremented by pre-kill biomass for killed cells |

## Key constants (`Closures`)

| name | value | source | meaning |
|:--|:--|:--|:--|
| `NVM` | `13` | `pft_parameters_var.f90:37` | total number of PFTs (including bare soil at index 0) |
| `NLEAFAGES` | `4` | `constantes_var.f90:150` | number of leaf-age classes |
| `NPARTS` | `8` | `constantes_var.f90:161` | number of biomass compartments |
| `NELEMENTS` | `1` | `constantes_var.f90:185` | number of chemical elements tracked |
| `ILEAF` | `0` | `constantes_var.f90:153` | index of leaf compartment in biomass (Fortran=1) |
| `ISAPABOVE` | `1` | `constantes_var.f90:154` | index of above-ground sapwood |
| `ISAPBELOW` | `2` | `constantes_var.f90:155` | index of below-ground sapwood |
| `IHEARTABOVE` | `3` | `constantes_var.f90:156` | index of above-ground heartwood |
| `IHEARTBELOW` | `4` | `constantes_var.f90:157` | index of below-ground heartwood |
| `IROOT` | `5` | `constantes_var.f90:158` | index of root compartment |
| `IFRUIT` | `6` | `constantes_var.f90:159` | index of fruit/reproduction compartment |
| `ICARBRES` | `7` | `constantes_var.f90:160` | index of carbon-reserve compartment |
| `ICARBON` | `0` | `constantes_var.f90:186` | element index for carbon (Fortran=1) |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | near-zero threshold for kill predicates |
| `ZERO` | `0.0` | `constantes_var.f90:218` | literal zero used in biomass reset |
| `LARGE_VALUE` | `1.0e33` | `constantes_var.f90:131` | sentinel reset value for `when_growthinit` |
| `NPP_KILL_GRASS` | `500.0` | `lpj_kill.f90:157` | NPP longterm overwrite value for killed grass PFTs in the static branch |

## Shape-axis encoding

| axis | extent | binding | source |
|:--|:--|:--|:--|
| `npts` | runtime | read from `.shape[0]` at trace time | — |
| `nvm` | `13` | pinned (`Closures.NVM`) | `pft_parameters_var.f90:37` |
| `nleafages` | `4` | pinned (`Closures.NLEAFAGES`) | `constantes_var.f90:150` |
| `nparts` | `8` | pinned (`Closures.NPARTS`) | `constantes_var.f90:161` |
| `nelements` | `1` | pinned (`Closures.NELEMENTS`) | `constantes_var.f90:185` |

The `nvm` axis is statically unrolled: the Python `for j in range(1, C.NVM)` loop
is unrolled at trace time, producing a flat sequence of `where`-guarded
array operations (pattern A5 in the composition taxonomy).

## Composition pattern

```
kill = D2 ∘ D1 ∘ A5
```

- **A5** — the PFT axis `DO j = 2, nvm` is statically unrolled.
- **D1** — per-cell kill predicates and per-PFT table predicates
  (`NATURAL`, `IS_TREE`) as boolean masks.
- **D2** — scalar mode-flag dispatch (`ok_dgvm`, `lpj_gap_const_mort`)
  encoded as traced `mode_param` keywords + `jnp.where` dispatch.

## Scope and caveats

`lai` and `whichroutine` appear in the Fortran formal argument list but are
body-inactive and are not part of the logical I/O surface.

The operator processes **only natural PFTs** (`Closures.NATURAL[j] == True`);
managed/crop PFTs (indices 11–12 in the default 13-PFT deployment) are
unconditionally skipped at trace time.

A biomass-conservation residual (`|sum(biomass + bm_to_litter)_post −
_pre| / |..._pre|`) is a useful physical sanity check on each cell after
the operator runs.
