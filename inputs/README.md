> **English** · [中文](README-zh.md)

# Example inputs — real-climate forcings + carbon pools (2°)

Prebuilt, redistributable example data that lets the DGVM-STOMATE chain run as a
**forward model on real climate** with no raw downloads. Both files are derived
products on the **same 2° global land vector** (`npts = 5391` land cells of a
90×180 regular lat/lon grid), so they compose without any reindexing.

```
inputs/
  real_forcings_2deg.npz                      # 0.4 MB — 5 climate forcings + grid sidecar
  real_pools_2deg.npz                         # 7.8 MB — 4 ModelState carbon pools + raw totals
```

These are the cached outputs of the regridding pipeline in
`orchidee_dgvm.preprocessing.forcing_real` and `orchidee_dgvm.preprocessing.pools_real`. Because
`load_or_build()` returns the cache when present, **using them needs only the
core deps (`jax`, `numpy`)** — the `realdata` extra (`rasterio`, `pyhdf`,
`pyproj`, `global-land-mask`) is required only to *rebuild* them from raw rasters.

## How to use

```python
from orchidee_dgvm.dynamics import driver

# Forward model — one model day on real WorldClim climate + real carbon pools:
out = driver.run(res_deg=2.0, data_dir="inputs", real_pools=True, pools_dir="inputs")
# out: the final ModelState — the 32 fields as top-level keys
#      (out["biomass"], out["veget_cov_max"], …) on the 5391-cell land vector
out["grid"]            # lat/lon sidecar (edges, per-cell coords, land index)

# Spin-up to equilibrium — the same driver under the until_converged stopping rule:
out = driver.run(res_deg=2.0, data_dir="inputs", until_converged=True, max_years=50)
out["trajectory"]      # year-by-year global ind / cover / biomass + convergence flag
```

`data_dir="inputs"` resolves relative to the process working directory; pass an
absolute path if you run from elsewhere. The loader keys files by `res_deg` and
matches `real_forcings_2deg.npz` automatically. The pools sit flat in the same
directory, so pass `pools_dir="inputs"` — the chain otherwise looks for them under
`<data_dir>/real_pools/`.

---

## `real_forcings_2deg.npz` — climate forcings

The chain's 5 observable boundary forcings on the land vector, plus the grid
sidecar. `driver.run` overwrites only these 5 ports of the synthetic chain
inputs (under strict shape/dtype-parity assertions); everything else stays
synthetic-seeded.

| key | shape | units | derivation |
|---|---|---|---|
| `precip_annual` | `(5391,)` | mm/yr | WorldClim **BIO12** (annual precipitation), clipped ≥ 0 |
| `gdd0` | `(5391,)` | degree-days | Σ₁₂ months `clip(tavg_m, 0, ∞) · ndays_m` from 12 monthly WorldClim `tavg` tiles |
| `t2m_daily` | `(5391,)` | K | WorldClim **BIO1** (annual mean T, °C) + 273.15 |
| `t2m_min_daily` | `(5391,)` | K | WorldClim **BIO6** (min T of coldest month, °C) + 273.15 |
| `resolution` | `(5391, 2)` | m | `[dx = res·111320·cos(lat), dy = res·111320]` (dx shrinks with latitude) |
| `lat_pts`, `lon_pts` | `(5391,)` | ° | cell-center coords of each land cell |
| `land_flat_index` | `(5391,)` | — | C-order flat index of each land cell into the 90×180 grid |
| `lat_e`, `lon_e` | `(91,)`, `(181,)` | ° | grid cell edges (for plotting / pcolormesh) |
| `nlat`, `nlon`, `res_deg` | scalar | — | grid metadata (90, 180, 2.0) |

**Source:** WorldClim 2.1, 10-arc-minute tiles (`bio1`, `bio6`, `bio12`,
`tavg_01…12`), https://worldclim.org. Free for academic/non-commercial use, but
the tiles **may not be redistributed** — which is why this repo ships the derived
2° aggregate, not the raw tiles. For a fully redistributable rebuild, substitute
CHELSA (CC-BY).

**Regridding:** each fine WorldClim pixel is binned to the 2° cell containing its
center; per-cell values are a NaN-ignoring **block-average** (`bincount` of
sums/counts). The land mask comes from `global_land_mask`.

---

## `real_pools_2deg.npz` — carbon pools

Observation-derived initial values for the 4 ModelState carbon-pool fields, on
the same land vector. `driver.run(real_pools=True)` injects these in place of
the synthetic pools (strict shape parity, never broadcast). Shape symbols:
`NVM=13` PFTs, `NPARTS=8` biomass compartments, `NELEMENTS=1`, `NCARB=3` soil
pools.

**Model-ready pools (what the chain consumes):**

| key | shape | units | meaning |
|---|---|---|---|
| `biomass` | `(5391, 13, 8, 1)` | gC/m² | live biomass C, split into 8 allometric parts |
| `carbon` | `(5391, 3, 13)` | gC/m² | soil C, 3 pools (active/slow/passive) — note axis order `(npts, ncarb, nvm)` |
| `npp_longterm` | `(5391, 13)` | gC/m²/yr | prescribed productivity driver |
| `veget_cov_max` | `(5391, 13)` | fraction | per-PFT max cover (rows ≈ sum to 1) |

**Raw regridded totals (diagnostics / provenance, not consumed by the chain):**
`agb_c`, `bgb_c`, `total_live_c`, `soc_total`, `npp` `(5391,)`; `veget_max`
`(5391, 13)`. Plus the same grid sidecar keys as the forcings file.

**Sources** (the machine-readable form previously shipped as a `*.provenance.json`
sidecar — now inlined as a JSON block at the foot of this file):

| field | dataset | native | license |
|---|---|---|---|
| biomass | Spawn & Gibbs 2020, Harmonized AGB/BGB Carbon 2010 — ORNL DAAC, DOI [10.3334/ORNLDAAC/1763](https://doi.org/10.3334/ORNLDAAC/1763) | 300 m, Mg C/ha | CC-BY 4.0 |
| soil_carbon | SoilGrids 2.0 OCS 0–30 cm — ISRIC (Poggio et al. 2021) | ~250 m, t/ha | CC-BY 4.0 |
| npp | MODIS MOD17A3HGF v061 2020 — NASA LP DAAC | 500 m sinusoidal, kgC/m²/yr | NASA open |
| pft | ESA CCI Land Cover PFT v2.0.8 (Harper et al. 2023), DOI [10.5285/26a0f46c95ee4c29b5c650b129aab788](https://doi.org/10.5285/26a0f46c95ee4c29b5c650b129aab788) | 300 m | CEDA (attribution) |

**Regridding:** native 250–500 m rasters are block-averaged to 2° (far coarser
than native). MOD17 sinusoidal HDF-EOS granules are reprojected to lon/lat with
`pyproj`; SoilGrids (Interrupted Goode Homolosine) with `rasterio.warp`; the CCI
PFT NetCDF is decimated-read with `rasterio` and cross-walked to ORCHIDEE's 13
PFTs. Unit conversions are applied to gC/m² (biomass, soil) and gC/m²/yr (NPP).

### ⚠ Placeholder partitions (modeling assumptions, **not** measurements)

The observations give *totals*; the model needs *partitions* the data does not
carry. These are documented assumptions, to be refined (ideally settled by a
short spin-up once the carbon-cycle operators land):

- **8-part biomass split** — `[0.03, 0.10, 0.04, 0.45, 0.18, 0.15, 0.01, 0.04]`
  over `(leaf, sap_above, sap_below, heart_above, heart_below, root, fruit,
  carbres)`.
- **3-pool soil split** — `[0.02, 0.28, 0.70]` over `(active, slow, passive)`.
- **Per-PFT broadcast** of each cell's NPP and soil-C density.
- **CCI → ORCHIDEE PFT cross-walk** (`_pools_regrid_pft`).

### Scope caveat

This chain is the vegetation-**structure** tail of STOMATE — it has no
photosynthesis/allocation/respiration/turnover/soil-decomposition. With
`real_pools=True` the pools are **injected and redistributed** (by mortality,
cover change), **not evolved**. So this path is a real-data *plumbing* run (real
inputs flow through, outputs stay finite), not a carbon-balance simulation. A
full carbon cycle is a documented roadmap, not a current claim.
