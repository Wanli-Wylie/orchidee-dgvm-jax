"""Regrid MOD17A3HGF annual NPP onto the DGVM-STOMATE chain's land-cell vector.

Host-local helper for the ORCHIDEE real-carbon pipeline. Averages the 290
MODIS sinusoidal HDF4 tiles of 500 m annual Net Primary Productivity onto the
same coarse global lat/lon land grid that ``forcing_real`` builds, so the
regridded NPP aligns 1:1 with the chain's forcing vectors.

Why pyhdf (not rasterio): the rasterio/GDAL wheel available on this host
cannot open these MOD17A3HGF HDF4-EOS files (``RasterioIOError: ... not
recognized as being in a supported file format``). ``pyhdf`` reads the
``Npp_500m`` SDS directly.

Geolocation: MODIS Sinusoidal on a sphere (a = b = 6371007.181 m). Pixel
centers are projected from sinusoidal (x, y) to (lon, lat) via pyproj, then
binned into the coarse grid. Each tile is streamed independently — the full
290-tile stack is never held in RAM.

Run env (from repo root)::

    PYTHONPATH=$PWD uv run --no-project --with pyhdf --with pyproj \\
        --with numpy --with global_land_mask python \\
        chains/orchidee/dgvm_stomate/_pools_regrid_npp.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

# --- MODIS Sinusoidal 500 m tile geometry (sphere a = b = 6371007.181 m) ---
_PIX_M = 463.31271653            # 500 m pixel edge length in projection metres
_SPAN_M = 1111950.519667         # one tile span (2400 * _PIX_M) in metres
_X0 = -20015109.354              # sinusoidal x of the global grid's left edge
_Y0 = 10007554.677               # sinusoidal y of the global grid's top edge
_NTILE = 2400                    # 500 m tile is 2400 x 2400 pixels

# Npp_500m valid range is [-30000, 32700]; anything above 32700 is a fill code
# (_FillValue 32767, water 32766, barren 32765, snow/ice 32764, wetland 32763,
# urban 32762, unclassified 32761). Scale 0.0001 -> kgC/m2/yr; * 1000 -> gC.
_NPP_FILL_GT = 32700
_NPP_TO_GC = 0.1                 # scale_factor (1e-4) * 1000 (kg -> g)

_SINU_CRS = (
    "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 "
    "+a=6371007.181 +b=6371007.181 +units=m +no_defs"
)

# Subsample stride within a tile. The target grid is coarse (>= 1 deg), so
# every-Nth-pixel sampling keeps ample coverage while cutting reprojection
# cost. Stride 4 keeps 600 x 600 = 360k samples per tile.
_STRIDE = 4

_TILE_RE = re.compile(r"\.h(\d{2})v(\d{2})\.")


def _parse_hv(name: str) -> tuple[int, int] | None:
    """Extract (h, v) tile indices from a MOD17A3HGF filename, or None."""
    m = _TILE_RE.search(name)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def _read_npp(path: Path) -> np.ndarray:
    """Read the raw int16 ``Npp_500m`` SDS (2400 x 2400) from an HDF4 tile."""
    from pyhdf.SD import SD, SDC

    sd = SD(str(path), SDC.READ)
    try:
        return np.asarray(sd.select("Npp_500m")[:])
    finally:
        sd.end()


def regrid_npp(
    data_dir: str | Path,
    g: dict[str, Any],
    land_flat_index: np.ndarray,
) -> dict[str, np.ndarray]:
    """Average MOD17A3HGF NPP tiles onto the coarse land-cell vector.

    Parameters
    ----------
    data_dir
        Directory of ``MOD17A3HGF.A*.h{HH}v{VV}.061.*.hdf`` tiles.
    g
        Grid dict from ``forcing_real.build_grid(res_deg)``.
    land_flat_index
        Flat (C-order) coarse-cell indices of the land vector, from
        ``forcing_real._land_index(g)``.

    Returns
    -------
    dict with one key ``"npp"`` -> float64 array of shape ``(npts,)``, mean
    annual NPP in gC/m^2/yr on each land cell. Cells with no valid MODIS
    pixel are 0.0.
    """
    from pyproj import Transformer

    data_dir = Path(data_dir)
    nlat, nlon = int(g["nlat"]), int(g["nlon"])
    ncoarse = nlat * nlon
    res_deg = 180.0 / nlat

    tr = Transformer.from_crs(_SINU_CRS, "EPSG:4326", always_xy=True)

    # Per-coarse-cell running accumulators over all tiles.
    sums = np.zeros(ncoarse, dtype=np.float64)
    counts = np.zeros(ncoarse, dtype=np.float64)

    # Subsampled pixel index grid, shared by every tile.
    idx = np.arange(0, _NTILE, _STRIDE)
    J, I = np.meshgrid(idx, idx)          # (n, n); J = col, I = row
    Jf = J.ravel().astype(np.float64)
    If = I.ravel().astype(np.float64)

    tiles = sorted(p for p in data_dir.glob("MOD17A3HGF.*.hdf"))
    for path in tiles:
        hv = _parse_hv(path.name)
        if hv is None:
            continue
        h, v = hv

        npp = _read_npp(path)[::_STRIDE, ::_STRIDE].ravel()
        keep = npp <= _NPP_FILL_GT
        if not keep.any():
            continue

        # Sinusoidal coords of the kept pixel centers for this tile.
        x = _X0 + h * _SPAN_M + (Jf[keep] + 0.5) * _PIX_M
        y = _Y0 - v * _SPAN_M - (If[keep] + 0.5) * _PIX_M
        lon, lat = tr.transform(x, y)
        lon = np.asarray(lon)
        lat = np.asarray(lat)

        finite = np.isfinite(lon) & np.isfinite(lat)
        if not finite.any():
            continue

        vals = npp[keep][finite] * _NPP_TO_GC
        lat = lat[finite]
        lon = lon[finite]

        ci = np.clip(np.floor((lat + 90.0) / res_deg).astype(np.int64),
                     0, nlat - 1)
        cj = np.clip(np.floor((lon + 180.0) / res_deg).astype(np.int64),
                     0, nlon - 1)
        flat = ci * nlon + cj

        sums += np.bincount(flat, weights=vals, minlength=ncoarse)
        counts += np.bincount(flat, minlength=ncoarse)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean2d = np.where(counts > 0, sums / counts, 0.0)

    npp_land = mean2d[np.asarray(land_flat_index)].astype(np.float64)
    return {"npp": npp_land}


if __name__ == "__main__":
    from orchidee_dgvm.chain import forcing_real

    DATA_DIR = (
        Path(__file__).resolve().parent / "data" / "real_pools" / "mod17"
    )

    def _smoke(res_deg: float) -> dict[str, np.ndarray]:
        g = forcing_real.build_grid(res_deg)
        land_flat_index, lat_pts, lon_pts = forcing_real._land_index(g)
        out = regrid_npp(DATA_DIR, g, land_flat_index)
        npp = out["npp"]
        nz = npp > 0
        print(f"\n=== res_deg = {res_deg} ===")
        print(f"  shape           : {npp.shape}  (npts land cells)")
        print(f"  dtype           : {npp.dtype}")
        print(f"  % nonzero/land  : {100.0 * nz.mean():.1f}%")
        if nz.any():
            v = npp[nz]
            print(f"  min/max (nz)    : {v.min():.1f} / {v.max():.1f} "
                  "gC/m^2/yr")
            print(f"  mean over land  : {v.mean():.1f} gC/m^2/yr (nonzero "
                  f"cells); {npp.mean():.1f} incl. zeros")

        # Spot checks: Sahara should be ~0, Amazon should be high.
        def _near(lat0: float, lon0: float, label: str) -> None:
            d = (lat_pts - lat0) ** 2 + (lon_pts - lon0) ** 2
            k = int(np.argmin(d))
            print(f"  {label:8s} @({lat_pts[k]:.1f},{lon_pts[k]:.1f}): "
                  f"{npp[k]:.1f} gC/m^2/yr")

        _near(23.0, 13.0, "Sahara")     # central Sahara desert
        _near(-3.0, -62.0, "Amazon")    # central Amazon basin
        return out

    _smoke(2.0)
    _smoke(1.0)
    print("\nOK: regrid_npp runs at res_deg 2.0 and 1.0.")
