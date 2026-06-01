> **English** · [中文](../operators-zh/cover.md)

# cover — carbon-conservation dilution-rescale on coverage change

`cover` rebalances biomass, litter, soil-carbon, and respiration pools whenever
vegetation fractional coverage changes between two consecutive DGVM steps. It
sits at the end of the DGVM vegetation-dynamics sequence (fire → kill → gap →
light → establish → crown → **cover**), reconciling all carbon-cycle pools with
the newly computed `veget_cov_max` before the next timestep begins.

The implementation lives at `src/orchidee_dgvm/operators/orchidee_cover.py`.

Source-of-record: `SUBROUTINE cover` @ `src_stomate/lpj_cover.f90`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

## Algorithm

The body executes in two sequential phases.

**Phase 1 — new `veget_cov_max` (source L427–L453).** For each grid point the
operator partitions PFTs into three groups: the bare-soil tile
(`IBARE_SECHIBA = 0`), natural non-bare PFTs, and agricultural non-bare PFTs.
Agricultural cover fractions are taken as given (they come in through
`veget_cov_max`). Crown cover for each natural PFT is computed as
`crown_cover = ind × cn_ind`. If the summed natural crown cover exceeds the
fraction of land not already assigned to agriculture (`frac_nat`), all natural
PFTs are scaled down proportionally (`nat_scale = frac_nat / sum_natveg`); the
guard `frac_nat > MIN_STOMATE` prevents division by near-zero. Bare-soil cover is
then set to the residual: `max(1 − Σ veget_cov_max[1:], 0)`.

**Phase 2 — carbon-conservation dilution-rescale (source L1455–1534).** The
coverage delta `Δ = veget_cov_max − veget_cov_max_old` drives a donor/recipient
redistribution. PFTs with `Δ < −MIN_STOMATE` are donors; their fractional
weight in the total shrinkage is `donor_weight[j] = Δ[j] / Σ_donor Δ`. For
each expanding PFT (`Δ > MIN_STOMATE`) the new per-unit-area pool concentration
is:

```
pool_new[j] = (pool_old[j] × cov_old[j] + dilu[j] × Δ[j]) / cov_new[j]
```

where `dilu[j] = Σ_k donor_weight[k] × pool_old[k]` is the donor-weighted
mean. This pattern is applied separately to `litter` (5-D einsum over nlitt/nvm/nlevs/nelements),
`carbon` (3-D), `turnover_daily` and `bm_to_litter` (4-D), and all 2-D flux
fields (`gpp_daily`, `resp_growth`, `resp_maint`, `resp_hetero`,
`resp_hetero_litter`, `resp_hetero_soil`, `co2_to_bm`, `co2_fire`).
Biomass is rescaled for mass conservation separately: wherever
`veget_cov_max > MIN_STOMATE`, `biomass_new = biomass_old × cov_old / cov_new`
(no donor-donation, source L1530–1532).

`lai` is carried through the full argument list for interface symmetry but is
neither read nor written by the body.

## JIT entry point

```python
JITTED_OP = jax.jit(cover, static_argnames=("probe_id", "ok_dgvm_i"))
```

| Static kwarg | Type | Default | What it gates |
|---|---|---|---|
| `ok_dgvm_i` | `int` (0 or 1) | `1` | When `0`, mirrors the F90 `IF (ok_dgvm) THEN … END IF` at L1426: the entire body is skipped and all 15 output ports equal their inputs. Folded at JAX trace time. |
| `probe_id` | `str` | `""` | Trace-only label; consumed and deleted before any computation (`del probe_id`). No effect on numerics. |

## Inputs

All fields are `float64` unless noted. Shape notation uses the axis names from
the module docstring; `npts` and `nvm` are runtime-generic (read from tensor
shapes); the remaining axes are preserved-as-source.

| Field | Shape | Intent | Description |
|---|---|---|---|
| `cn_ind` | `(npts, nvm)` | in | Crown area per individual per PFT |
| `ind` | `(npts, nvm)` | in | Number of individuals per PFT |
| `veget_cov_max_old` | `(npts, nvm)` | in | Fractional cover at the previous DGVM step |
| `lai` | `(npts, nvm)` | inout (pass-through) | Leaf area index — carried unchanged |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | inout | Litter pools |
| `carbon` | `(npts, ncarb, nvm)` | inout | Soil carbon pools |
| `biomass` | `(npts, nvm, nparts, nelements)` | inout | Biomass compartments |
| `veget_cov_max` | `(npts, nvm)` | inout | Fractional cover (updated in Phase 1) |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | inout | Daily turnover flux |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | inout | Biomass-to-litter flux |
| `co2_to_bm` | `(npts, nvm)` | inout | CO₂-to-biomass flux |
| `co2_fire` | `(npts, nvm)` | inout | CO₂ fire emission flux |
| `resp_hetero` | `(npts, nvm)` | inout | Total heterotrophic respiration |
| `resp_hetero_litter` | `(npts, nvm)` | inout | Litter heterotrophic respiration |
| `resp_hetero_soil` | `(npts, nvm)` | inout | Soil heterotrophic respiration |
| `resp_maint` | `(npts, nvm)` | inout | Maintenance respiration |
| `resp_growth` | `(npts, nvm)` | inout | Growth respiration |
| `gpp_daily` | `(npts, nvm)` | inout | Daily gross primary production |
| `natural` | `(nvm,)` | in (bool, wire-staged) | Per-PFT flag: `True` = natural PFT |

## Output ports

The 15 ports listed in `OUTPUT_PORTS` are re-emitted in source-arglist order.

| Port | Shape | Description |
|---|---|---|
| `lai` | `(npts, nvm)` | Pass-through (body does not modify) |
| `litter` | `(npts, nlitt, nvm, nlevs, nelements)` | Dilution-rescaled litter pools |
| `carbon` | `(npts, ncarb, nvm)` | Dilution-rescaled soil carbon |
| `biomass` | `(npts, nvm, nparts, nelements)` | Mass-conserved biomass |
| `veget_cov_max` | `(npts, nvm)` | Updated fractional cover |
| `turnover_daily` | `(npts, nvm, nparts, nelements)` | Dilution-rescaled turnover flux |
| `bm_to_litter` | `(npts, nvm, nparts, nelements)` | Dilution-rescaled biomass-to-litter |
| `co2_to_bm` | `(npts, nvm)` | Dilution-rescaled CO₂-to-biomass |
| `co2_fire` | `(npts, nvm)` | Dilution-rescaled fire emission |
| `resp_hetero` | `(npts, nvm)` | Dilution-rescaled heterotrophic resp. |
| `resp_hetero_litter` | `(npts, nvm)` | Dilution-rescaled litter resp. |
| `resp_hetero_soil` | `(npts, nvm)` | Dilution-rescaled soil resp. |
| `resp_maint` | `(npts, nvm)` | Dilution-rescaled maintenance resp. |
| `resp_growth` | `(npts, nvm)` | Dilution-rescaled growth resp. |
| `gpp_daily` | `(npts, nvm)` | Dilution-rescaled daily GPP |

## Closures

Constants from `class Closures`, each line-mapped to the source-of-record at
commit `79e97066`:

| Name | Value | Source module | Meaning |
|---|---|---|---|
| `ZERO` | `0.0` | `constantes_var.f90:218` | Floating-point zero |
| `UN` | `1.0` | `constantes_var.f90:220` | Floating-point one |
| `MIN_STOMATE` | `1.0e-8` | `constantes_var.f90:130` | Floor used to guard divisions and enable/disable updates |
| `IBARE_SECHIBA` | `0` | F90 `ibare_sechiba = 1` (0-based) | Column index of the bare-soil tile in PFT arrays |
| `ICARBON` | `0` | F90 `icarbon = 1` (0-based) | Carbon-element index in the elements axis |

## Shape-axis encoding

| Axis | Kind | How resolved |
|---|---|---|
| `npts` | runtime-generic | `ind.shape[0]` |
| `nvm` | runtime-generic | `veget_cov_max.shape[1]` |
| `nparts` | preserved-as-source | `biomass.shape[2]` |
| `nelements` | preserved-as-source | `biomass.shape[3]` |
| `nlitt` | preserved-as-source | `litter.shape[1]` |
| `nlevs` | preserved-as-source | `litter.shape[3]` |
| `ncarb` | preserved-as-source | `carbon.shape[1]` |

## Notes

**`co2_fire` threading.** `co2_fire` is an in-place port (not a pure output).
The chain must thread it explicitly because it may be updated by both the fire
operator and cover within the same timestep.

**Biomass rescale vs. dilution.** Biomass uses a different conservation
strategy from the other pools: no donor-donation step, only a straight
coverage-ratio rescale (`biomass × cov_old / cov_new`), conditional on
`veget_cov_max > MIN_STOMATE`. This matches source L1530–1532 exactly.

**Tolerance.** The donor/recipient dilution involves a chain of einsum, where,
and divide operations over full chain-state tensors; expected numerical agreement
with a reference implementation is `atol=1e-10, rtol=1e-7` (looser than simpler
operators).
