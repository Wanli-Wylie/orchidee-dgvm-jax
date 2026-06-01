"""Raster regridders for the ORCHIDEE real-carbon pipeline.

Host-local helper (analogous to ``forcing_real``): regrids two committed-recipe,
uncommitted-bytes GeoTIFF carbon products onto the SAME land-cell vector the
DGVM-STOMATE dynamics uses, aligned to ``forcing_real``'s land index. The returned
arrays are shape ``(npts,)`` in C-order over ``land_flat_index`` — directly
co-indexable with every forcing the step consumes.

Two products, both reduced to **gC/m²**:

PRODUCT 1 — Biomass carbon (Spawn & Gibbs 2020), EPSG:4326 fine raster.
  Aboveground + belowground living-biomass carbon, 2010. Reuses
  ``forcing_real``'s fine→coarse block-average idiom directly (a decimated
  overview read keeps the 129600×52201 tiles tractable). Stored uint16 carries
  a ×10 scale → Mg C/ha; 1 Mg C/ha = 100 gC/m².

PRODUCT 2 — Soil organic carbon (SoilGrids 2.0, OCS 0–30 cm, 5000 m), in the
  Interrupted Goode Homolosine equal-area CRS (ESRI:54052), NOT lat/lon. Warped
  to a regular EPSG:4326 grid (``rasterio.warp.reproject`` with
  ``Resampling.average``) before the same lat/lon block-average. Stored int16
  carries a ×10 scale → t/ha; 1 t/ha = 100 gC/m².

Grid contract (shared with the dynamics package, guarantees npts alignment)::

    from orchidee_dgvm.preprocessing import forcing_real
    g = forcing_real.build_grid(res_deg)
    land_flat_index, lat_pts, lon_pts = forcing_real._land_index(g)

Heavy geo deps (``rasterio``, ``global_land_mask``) are imported lazily.

Run env (from repo root)::

    uv run --no-project --with rasterio --with numpy \
        --with global_land_mask python \
        -m orchidee_dgvm.preprocessing._pools_regrid_geotiff
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.preprocessing import forcing_real

# Biomass: uint16 carries a ×10 scale (stored/10 = Mg C/ha). Values at/near the
# uint16 ceiling are fill — none observed in this product (max ~2585), but we
# guard defensively.
_BIOMASS_SCALE = 10.0          # stored / scale -> Mg C/ha
_MGHA_TO_GM2 = 100.0           # 1 Mg C/ha == 100 gC/m²
_BIOMASS_FILL_GE = 60000       # stored >= this (near uint16 max 65535) -> fill

_BIOMASS_FILES = {
    "agb_c": "aboveground_biomass_carbon_2010.tif",
    "bgb_c": "belowground_biomass_carbon_2010.tif",
}

# SoilGrids OCS: int16 carries a ×10 scale (stored/10 = t/ha), nodata -32768.
_OCS_SCALE = 10.0              # stored / scale -> t/ha
_THA_TO_GM2 = 100.0           # 1 t/ha == 100 gC/m²
_OCS_NODATA = -32768
_OCS_FILE = "ocs_0-30cm_mean_5000.tif"

# Decimation: largest overview level whose decimated grid still oversamples the
# coarse grid by a wide margin keeps the block-average faithful while bounding
# memory. We target ~0.05° effective fine pixels regardless of res_deg.
_TARGET_FINE_DEG = 0.05


def _decimated_shape(ds, target_deg: float = _TARGET_FINE_DEG) -> tuple[int, int]:
    """Out-shape (h, w) for a decimated read at ~``target_deg`` resolution.

    Bounded by the native size and by the available overview factors so the
    read maps onto a real overview level (fast) rather than resampling natives.
    """
    deg_per_px_x = abs(ds.transform.a)
    deg_per_px_y = abs(ds.transform.e)
    fy = max(1, int(round(target_deg / deg_per_px_y))) if deg_per_px_y else 1
    fx = max(1, int(round(target_deg / deg_per_px_x))) if deg_per_px_x else 1
    h = max(1, min(ds.height, int(round(ds.height / fy))))
    w = max(1, min(ds.width, int(round(ds.width / fx))))
    return h, w


def _decimated_lonlat_centers(ds, h: int, w: int):
    """Cell-center lon/lat (1D each) of a decimated EPSG:4326 read of shape h×w."""
    T = ds.transform
    full_w_per_px = T.a * ds.width / w     # signed degrees per decimated col
    full_h_per_px = T.e * ds.height / h    # signed degrees per decimated row
    lon_centers = T.c + full_w_per_px * (np.arange(w) + 0.5)
    lat_centers = T.f + full_h_per_px * (np.arange(h) + 0.5)
    return lon_centers, lat_centers


def _bin_lonlat_to_land(
    values: np.ndarray,
    lon_centers: np.ndarray,
    lat_centers: np.ndarray,
    g: dict[str, Any],
    res_deg: float,
    land_flat_index: np.ndarray,
) -> np.ndarray:
    """Block-average a lon/lat fine field onto coarse cells, take at land.

    ``values`` is (h, w) with NaN for invalid pixels; ``lon_centers`` (w,) and
    ``lat_centers`` (h,) are the fine cell centers. Mirrors
    ``forcing_real._fine_to_coarse`` + ``_block_average``, then ravels at
    ``land_flat_index``. Coarse cells with no valid fine pixel -> 0.0.
    """
    nlat, nlon = g["nlat"], g["nlon"]
    ncoarse = nlat * nlon
    ci = np.clip(np.floor((lat_centers + 90.0) / res_deg).astype(np.int64),
                 0, nlat - 1)
    cj = np.clip(np.floor((lon_centers + 180.0) / res_deg).astype(np.int64),
                 0, nlon - 1)
    flat_idx = (ci[:, None] * nlon + cj[None, :]).ravel()

    a = values.ravel()
    valid = np.isfinite(a)
    sums = np.bincount(flat_idx[valid], weights=a[valid], minlength=ncoarse)
    counts = np.bincount(flat_idx[valid], minlength=ncoarse)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean2d = np.where(counts > 0, sums / counts, 0.0)
    # cells outside the raster's coverage (no valid pixel) stay 0.0
    return mean2d[land_flat_index]


def regrid_biomass_carbon(
    data_dir, g: dict[str, Any], land_flat_index: np.ndarray
) -> dict[str, np.ndarray]:
    """Regrid Spawn & Gibbs 2020 above/belowground biomass C onto land cells.

    Returns float64 (npts,) arrays in gC/m² aligned to ``land_flat_index``:
    ``{"agb_c", "bgb_c", "total_live_c"}``. Cells outside the product's
    84N..~61S coverage (or with no valid fine pixel) are 0.
    """
    import rasterio
    import rasterio.enums

    data_dir = Path(data_dir)
    res_deg = float(180.0 / g["nlat"])
    out: dict[str, np.ndarray] = {}

    for key, fname in _BIOMASS_FILES.items():
        path = data_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Spawn & Gibbs biomass tile not found: {path}\n"
                f"Expected EPSG:4326 GeoTIFF (Mg C/ha, ×10 stored)."
            )
        with rasterio.open(path) as ds:
            h, w = _decimated_shape(ds)
            raw = ds.read(
                1, out_shape=(h, w),
                resampling=rasterio.enums.Resampling.average,
            ).astype(np.float64)
            lon_centers, lat_centers = _decimated_lonlat_centers(ds, h, w)

        # fill near uint16 ceiling -> drop; honor an explicit nodata if set
        raw = np.where(raw >= _BIOMASS_FILL_GE, np.nan, raw)
        # stored ×10 -> Mg C/ha -> gC/m²  ==>  stored * (100/10) = stored * 10
        gm2 = raw * (_MGHA_TO_GM2 / _BIOMASS_SCALE)
        out[key] = _bin_lonlat_to_land(
            gm2, lon_centers, lat_centers, g, res_deg, land_flat_index
        ).astype(np.float64)

    out["total_live_c"] = (out["agb_c"] + out["bgb_c"]).astype(np.float64)
    return out


def regrid_soil_carbon(
    data_dir, g: dict[str, Any], land_flat_index: np.ndarray
) -> dict[str, np.ndarray]:
    """Regrid SoilGrids 2.0 OCS 0–30 cm onto land cells (gC/m²).

    The source is the Interrupted Goode Homolosine equal-area CRS (ESRI:54052),
    so it is first warped to a regular EPSG:4326 grid (Resampling.average) and
    then block-averaged onto the coarse grid like the lat/lon products. Returns
    float64 (npts,): ``{"soc_total"}`` in gC/m² (0–30 cm stock).
    """
    import rasterio
    import rasterio.enums
    import rasterio.warp
    from rasterio.crs import CRS

    data_dir = Path(data_dir)
    res_deg = float(180.0 / g["nlat"])
    path = data_dir / _OCS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"SoilGrids OCS tile not found: {path}\n"
            f"Expected ESRI:54052 GeoTIFF (t/ha, ×10 stored, nodata -32768)."
        )

    # Warp to a regular EPSG:4326 grid at ~_TARGET_FINE_DEG resolution covering
    # the globe; equal-area -> lat/lon mean-resampling is the reproject step.
    dst_crs = CRS.from_epsg(4326)
    fine_deg = _TARGET_FINE_DEG
    dst_h = int(round(180.0 / fine_deg))
    dst_w = int(round(360.0 / fine_deg))
    # north-up affine: origin top-left (-180, 90), +lon east, -lat down
    dst_transform = rasterio.transform.from_origin(-180.0, 90.0, fine_deg, fine_deg)
    lon_centers = -180.0 + fine_deg * (np.arange(dst_w) + 0.5)
    lat_centers = 90.0 - fine_deg * (np.arange(dst_h) + 0.5)

    with rasterio.open(path) as ds:
        src = ds.read(1)
        warped = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
        rasterio.warp.reproject(
            source=src,
            destination=warped,
            src_transform=ds.transform,
            src_crs=ds.crs,
            src_nodata=float(_OCS_NODATA),
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=rasterio.enums.Resampling.average,
        )

    # mask nodata (warp may also have propagated the fill where average touched
    # only nodata cells -> NaN already); stored ×10 -> t/ha -> gC/m²
    warped = np.where(warped <= _OCS_NODATA + 1, np.nan, warped)
    gm2 = warped * (_THA_TO_GM2 / _OCS_SCALE)
    soc = _bin_lonlat_to_land(
        gm2, lon_centers, lat_centers, g, res_deg, land_flat_index
    ).astype(np.float64)
    return {"soc_total": soc}


# ---------------------------------------------------------------------------
# Self-contained smoke test.
# ---------------------------------------------------------------------------
def _smoke(res_deg: float) -> None:
    import numpy as np

    data_root = Path(__file__).resolve().parent / "data" / "real_pools"
    biomass_dir = data_root / "biomass"
    soil_dir = data_root / "soilgrids"

    g = forcing_real.build_grid(res_deg)
    land_flat_index, lat_pts, lon_pts = forcing_real._land_index(g)
    npts = land_flat_index.size

    print(f"\n================ res_deg = {res_deg} ================")
    print(f"grid: nlat={g['nlat']} nlon={g['nlon']}  npts(land)={npts}")

    def _cell(name: str, vec: np.ndarray, lat0: float, lon0: float) -> float:
        d = (lat_pts - lat0) ** 2 + (lon_pts - lon0) ** 2
        i = int(np.argmin(d))
        v = float(vec[i])
        print(f"    {name:<28} lat={lat_pts[i]:+6.1f} lon={lon_pts[i]:+7.1f}"
              f"  = {v:12.1f} gC/m²")
        return v

    def _report(label: str, vec: np.ndarray) -> None:
        finite = np.isfinite(vec)
        pct = 100.0 * finite.mean()
        sub = vec[finite]
        print(f"  {label}: shape={vec.shape} finite={pct:5.1f}%"
              f"  min={sub.min():.1f} max={sub.max():.1f} mean={sub.mean():.1f}")

    bio = regrid_biomass_carbon(biomass_dir, g, land_flat_index)
    print("-- biomass (gC/m²) --")
    for k in ("agb_c", "bgb_c", "total_live_c"):
        _report(k, bio[k])
    print("  sanity cells (total_live_c):")
    _cell("Sahara (~23N,13E)", bio["total_live_c"], 23.0, 13.0)
    _cell("Amazon (~-3,-60)", bio["total_live_c"], -3.0, -60.0)
    _cell("Congo (~0,22E)", bio["total_live_c"], 0.0, 22.0)

    soil = regrid_soil_carbon(soil_dir, g, land_flat_index)
    print("-- soil (gC/m²) --")
    _report("soc_total", soil["soc_total"])
    print("  sanity cells (soc_total):")
    _cell("Sahara (~23N,13E)", soil["soc_total"], 23.0, 13.0)
    _cell("W.Siberia bog(~62N,75E)", soil["soc_total"], 62.0, 75.0)
    _cell("Amazon (~-3,-60)", soil["soc_total"], -3.0, -60.0)


if __name__ == "__main__":
    _smoke(2.0)
    _smoke(1.0)
    print("\nOK")
