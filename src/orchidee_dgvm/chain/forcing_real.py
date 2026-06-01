"""Real-data forcing builder for the DGVM-STOMATE chain forward run.

Host-local PREREQUISITE for the ``orchidee.dgvm_stomate.jax_route_real`` atom —
analogous to the oracle binaries' ``build.sh``: the recipe is committed, the
bytes are not. Builds the chain's 5 observable boundary forcings
(``precip_annual``, ``gdd0``, ``t2m_daily``, ``t2m_min_daily``, ``resolution``)
on the land cells of a regular global lat/lon grid from WorldClim 2.1 climate
tiles, plus the lat/lon grid arrays the geomap analysis needs.

The validated reference is the channel POC
(``research/orchidee-chain-real-input-geomap/poc_driver.py`` /
``05-feasibility-poc.md``); this module is the committed, reusable form.

WorldClim prerequisite (no auth, ~87 MB; unzip the tiles into ``data_dir``,
which defaults to ``chains/orchidee/dgvm_stomate/data/``)::

    mkdir -p <data_dir> && cd <data_dir>
    curl -L -O https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_bio.zip
    curl -L -O https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_tavg.zip
    unzip -o wc2.1_10m_bio.zip && unzip -o wc2.1_10m_tavg.zip

WorldClim 2.1 is free for academic/non-commercial use but its tiles may NOT be
redistributed (so ``chains/**/data/`` is git-ignored). For a redistributable
pipeline substitute CHELSA (CC-BY); see
``research/orchidee-chain-real-input-geomap/02-data-sourcing.md`` §2.2.

Heavy geo deps (``rasterio``, ``global_land_mask``) are imported lazily inside
the build path, so loading a cached forcing npz needs neither.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# WorldClim 2.1 @ 10 arc-min tiles expected in data_dir (after unzip).
_BIO_TILES = {
    "bio1": "wc2.1_10m_bio_1.tif",    # annual mean temp (degC)
    "bio6": "wc2.1_10m_bio_6.tif",    # min temp of coldest month (degC)
    "bio12": "wc2.1_10m_bio_12.tif",  # annual precip (mm/yr)
}
_TAVG_TILES = [f"wc2.1_10m_tavg_{m:02d}.tif" for m in range(1, 13)]

_M_PER_DEG = 111_320.0
_NDAYS = np.array(
    [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64
)

_FETCH_HINT = (
    "WorldClim 2.1 10-arcmin tiles not found in {data_dir}.\n"
    "Fetch (~87 MB, no auth) — then re-run:\n"
    "  mkdir -p {data_dir} && cd {data_dir}\n"
    "  curl -L -O https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_bio.zip\n"
    "  curl -L -O https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_tavg.zip\n"
    "  unzip -o wc2.1_10m_bio.zip && unzip -o wc2.1_10m_tavg.zip\n"
    "(Or drop a prebuilt real_forcings_<res>deg.npz into {data_dir} to skip the tiles.)"
)


def build_grid(res_deg: float) -> dict[str, Any]:
    """Regular global lat/lon grid: cell centers, meshes, and edges."""
    nlat = int(round(180.0 / res_deg))
    nlon = int(round(360.0 / res_deg))
    lat_c = -90.0 + res_deg * (np.arange(nlat) + 0.5)
    lon_c = -180.0 + res_deg * (np.arange(nlon) + 0.5)
    LON, LAT = np.meshgrid(lon_c, lat_c)            # both (nlat, nlon)
    lat_e = np.linspace(-90.0, 90.0, nlat + 1)
    lon_e = np.linspace(-180.0, 180.0, nlon + 1)
    return dict(nlat=nlat, nlon=nlon, lat_c=lat_c, lon_c=lon_c,
                LAT=LAT, LON=LON, lat_e=lat_e, lon_e=lon_e)


def _land_index(g: dict[str, Any]):
    """Ordered npts land vector + parallel (lat,lon) via global_land_mask."""
    from global_land_mask import globe
    land2d = globe.is_land(g["LAT"], g["LON"])               # bool (nlat,nlon)
    land_flat_index = np.flatnonzero(land2d.ravel(order="C"))
    lat_pts = g["LAT"].ravel("C")[land_flat_index]
    lon_pts = g["LON"].ravel("C")[land_flat_index]
    return land_flat_index, lat_pts, lon_pts


def _fine_to_coarse(ds, g: dict[str, Any], res_deg: float) -> np.ndarray:
    """Flat coarse-cell index (C-row-major) each fine WorldClim pixel maps to."""
    H, W = ds.height, ds.width
    T = ds.transform
    lon_centers = T.c + T.a * (np.arange(W) + 0.5)
    lat_centers = T.f + T.e * (np.arange(H) + 0.5)
    ci = np.clip(np.floor((lat_centers + 90.0) / res_deg).astype(np.int64),
                 0, g["nlat"] - 1)
    cj = np.clip(np.floor((lon_centers + 180.0) / res_deg).astype(np.int64),
                 0, g["nlon"] - 1)
    return (ci[:, None] * g["nlon"] + cj[None, :]).ravel()


def _block_average(tif_path: Path, flat_idx: np.ndarray, ncoarse: int,
                   g: dict[str, Any]) -> np.ndarray:
    """NaN-ignoring block-average of a fine raster onto the coarse grid."""
    import rasterio
    with rasterio.open(tif_path) as ds:
        a = ds.read(1).astype(np.float64)
    a = np.where(a < -1e30, np.nan, a).ravel()
    valid = np.isfinite(a)
    sums = np.bincount(flat_idx[valid], weights=a[valid], minlength=ncoarse)
    counts = np.bincount(flat_idx[valid], minlength=ncoarse)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / counts, np.nan)
    return mean.reshape(g["nlat"], g["nlon"])


def _cache_path(data_dir: Path, res_deg: float) -> Path:
    return data_dir / f"real_forcings_{res_deg:g}deg.npz"


def build_real_forcings(data_dir: Path, res_deg: float = 2.0) -> dict[str, Any]:
    """Build the 5 real forcings + grid arrays from WorldClim tiles in data_dir.

    Caches the result to ``real_forcings_<res>deg.npz`` and returns it as a
    dict of ndarrays.
    """
    data_dir = Path(data_dir)
    missing = [t for t in (*_BIO_TILES.values(), *_TAVG_TILES)
               if not (data_dir / t).exists()]
    if missing:
        raise FileNotFoundError(_FETCH_HINT.format(data_dir=data_dir))

    import rasterio
    g = build_grid(res_deg)
    land_flat_index, lat_pts, lon_pts = _land_index(g)
    ncoarse = g["nlat"] * g["nlon"]

    with rasterio.open(data_dir / _BIO_TILES["bio1"]) as ds0:
        flat_idx = _fine_to_coarse(ds0, g, res_deg)

    bio1 = _block_average(data_dir / _BIO_TILES["bio1"], flat_idx, ncoarse, g)
    bio6 = _block_average(data_dir / _BIO_TILES["bio6"], flat_idx, ncoarse, g)
    bio12 = _block_average(data_dir / _BIO_TILES["bio12"], flat_idx, ncoarse, g)
    tavg = np.stack([_block_average(data_dir / t, flat_idx, ncoarse, g)
                     for t in _TAVG_TILES])
    gdd0_2d = np.nansum(np.clip(tavg, 0.0, None) * _NDAYS[:, None, None], axis=0)
    gdd0_2d = np.where(np.all(~np.isfinite(tavg), axis=0), np.nan, gdd0_2d)

    def at_land(field2d: np.ndarray) -> np.ndarray:
        return field2d.ravel("C")[land_flat_index]

    precip = np.clip(np.nan_to_num(at_land(bio12), nan=0.0), 0.0, None)
    t2m = np.nan_to_num(at_land(bio1), nan=0.0) + 273.15
    tmin = np.nan_to_num(at_land(bio6), nan=-10.0) + 273.15
    gdd0 = np.nan_to_num(at_land(gdd0_2d), nan=0.0)

    # real metric cell size (dx shrinks with cos(latitude); dy constant)
    dy = np.full(land_flat_index.size, res_deg * _M_PER_DEG)
    dx = res_deg * _M_PER_DEG * np.cos(np.deg2rad(lat_pts))
    resolution = np.stack([dx, dy], axis=1)

    forc: dict[str, Any] = {
        "precip_annual": precip.astype(np.float64),
        "gdd0": gdd0.astype(np.float64),
        "t2m_daily": t2m.astype(np.float64),
        "t2m_min_daily": tmin.astype(np.float64),
        "resolution": resolution.astype(np.float64),
        "lat_pts": lat_pts.astype(np.float64),
        "lon_pts": lon_pts.astype(np.float64),
        "land_flat_index": land_flat_index.astype(np.int64),
        "lat_e": g["lat_e"].astype(np.float64),
        "lon_e": g["lon_e"].astype(np.float64),
        "nlat": np.int64(g["nlat"]),
        "nlon": np.int64(g["nlon"]),
        "res_deg": np.float64(res_deg),
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(_cache_path(data_dir, res_deg), **forc)
    return forc


def load_or_build(data_dir: Path, res_deg: float = 2.0) -> dict[str, Any]:
    """Return the forcing dict: load the cache if present, else build it.

    Raises ``FileNotFoundError`` with the WorldClim fetch recipe if neither a
    cached npz nor the raw tiles are present in ``data_dir``.
    """
    data_dir = Path(data_dir)
    cache = _cache_path(data_dir, res_deg)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return build_real_forcings(data_dir, res_deg)
