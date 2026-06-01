"""CCI-PFT -> ORCHIDEE ``veget_max`` regridder (host-local pools prerequisite).

Builds the ORCHIDEE ``veget_max`` boundary field (per land cell, the fractional
area of each of ORCHIDEE's 13 PFTs, rows summing to ~1) from the ESA-CCI 300 m
PFT-Map product, aligned onto the DGVM-STOMATE chain's land vector.

Like ``forcing_real.py`` this is a committed *recipe*; the raw NetCDF is not
redistributed (``chains/**/data/`` is git-ignored). Source product::

    ESACCI-LC-L4-PFT-Map-300m-P1Y-2010-v2.0.8.nc

expected at ``data_dir = chains/orchidee/dgvm_stomate/data/real_pools/landcover/``.

The product holds 15 fractional-cover variables (int8, 0-100 % cover) on a full
global 0.00278 deg grid (lon=129600, lat=64800), one per NetCDF subdataset
(``NETCDF:"<path>":<VAR>``)::

    WATER, BARE, BUILT, GRASS-MAN, GRASS-NAT, SHRUBS-BD, SHRUBS-BE, SHRUBS-ND,
    SHRUBS-NE, INLAND-WATER, SNOWICE, TREES-BD, TREES-BE, TREES-ND, TREES-NE

(BD = broadleaf deciduous, BE = broadleaf evergreen, ND = needleleaf deciduous,
NE = needleleaf evergreen.) The full-resolution raster is ~8.4e9 px/var x 15, so
each subdataset is read *decimated* with ``rasterio``'s ``Resampling.average``
straight to the chain's coarse ``res_deg`` grid; % cover is divided by 100.

The CCI raster is **north-up** (row 0 = +90 deg lat, negative transform e), so
the read result is flipped to match ``forcing_real.build_grid``'s **south-up**
convention (``lat_c`` ascending from -90 to +90).

================================================================================
CROSS-WALK (SIMPLIFIED PLACEHOLDER -- SMOKE TEST ONLY)
================================================================================
This is a deliberately crude, documented placeholder cross-walk from the 15 CCI
PFT classes to ORCHIDEE's 13 PFTs, good enough to wire up the pools pipeline and
sanity-check the geography. It is **not** a validated land-cover map and should
be replaced (e.g. with the proper ORCHIDEE PFT map / LUH cross-walk) before any
quantitative carbon work.

ORCHIDEE 13 PFTs (``veget_max`` 0-based column 0..12):

    0  bare soil
    1  tropical  broadleaf  evergreen
    2  tropical  broadleaf  raingreen (deciduous)
    3  temperate needleleaf evergreen
    4  temperate broadleaf  evergreen
    5  temperate broadleaf  summergreen (deciduous)
    6  boreal    needleleaf evergreen
    7  boreal    broadleaf  summergreen (deciduous)
    8  boreal    needleleaf deciduous
    9  C3 grass
    10 C4 grass
    11 C3 agriculture
    12 C4 agriculture

Climate band is taken from the cell-center latitude (``lat_pts``):

    |lat| < 23.5         -> tropical
    23.5 <= |lat| < 55   -> temperate
    |lat| >= 55          -> boreal

Mapping rules (assumptions flagged inline):

  * Non-vegetated -> PFT0 (bare):
        BARE, BUILT, SNOWICE, WATER, INLAND-WATER.
    (ASSUMPTION: built-up and permanent snow/ice are lumped into "bare"; open
    water that survives the land mask is treated as bare too.)

  * TREES-BE (broadleaf evergreen):
        tropical  -> PFT1
        temperate -> PFT4
        boreal    -> PFT4   (boreal evergreen broadleaf is rare; folded to the
                             temperate evergreen-broadleaf PFT per the brief).

  * TREES-BD (broadleaf deciduous):
        tropical  -> PFT2 (raingreen)
        temperate -> PFT5 (summergreen)
        boreal    -> PFT7 (boreal summergreen)

  * TREES-NE (needleleaf evergreen):
        temperate -> PFT3
        boreal    -> PFT6
        tropical  -> PFT3   (needleleaf in the tropics is rare; folded to the
                             temperate needleleaf-evergreen PFT.)

  * TREES-ND (needleleaf deciduous):
        all bands -> PFT8   (boreal needleleaf deciduous; ORCHIDEE has no other
                             needleleaf-deciduous PFT, so it is the only target.)

  * SHRUBS-* (BD/BE/ND/NE):
        FOLDED INTO THE MATCHING TREE PFT BY LEAF TYPE (same band rules as the
        corresponding TREES-* class). i.e. SHRUBS-BE behaves like TREES-BE,
        SHRUBS-BD like TREES-BD, SHRUBS-ND like TREES-ND, SHRUBS-NE like
        TREES-NE. (ASSUMPTION/CHOICE: shrubs are woody, so they join the woody
        PFT of the same leaf habit rather than grass. This over-forests shrubland
        and is one of the crudest parts of the placeholder.)

  * GRASS-NAT (natural grass) -> C3/C4 by latitude:
        |lat| < 30 -> PFT10 (C4)   else -> PFT9 (C3)
    (ASSUMPTION: a single |lat|=30 deg threshold stands in for the real
    temperature/precip C3-vs-C4 photosynthetic split.)

  * GRASS-MAN (managed grass / cropland-ish) -> agriculture C3/C4 by latitude:
        |lat| < 30 -> PFT12 (C4)   else -> PFT11 (C3)
    (ASSUMPTION: "managed grass" is treated as agriculture; same |lat|=30 rule.)

After accumulation each land cell's 13 fractions are renormalized to sum to 1.
A cell whose only cover is non-vegetated (all mass in PFT0) trivially gives
``bare = 1``; a cell with no CCI cover at all (NaN/empty) also falls back to
``bare = 1`` so every row sums to exactly 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------
# CCI product layout
# ----------------------------------------------------------------------------
_NC_NAME = "ESACCI-LC-L4-PFT-Map-300m-P1Y-2010-v2.0.8.nc"

# All 15 fractional-cover subdataset names (int8, 0-100 % cover).
_COVER_VARS = (
    "WATER", "BARE", "BUILT", "GRASS-MAN", "GRASS-NAT",
    "SHRUBS-BD", "SHRUBS-BE", "SHRUBS-ND", "SHRUBS-NE", "INLAND-WATER",
    "SNOWICE", "TREES-BD", "TREES-BE", "TREES-ND", "TREES-NE",
)

# Non-vegetated classes -> PFT0 (bare) regardless of band.
_NONVEG_VARS = ("WATER", "BARE", "BUILT", "INLAND-WATER", "SNOWICE")

# Number of ORCHIDEE PFTs (veget_max columns).
N_PFT = 13

# Climate-band thresholds (deg latitude, absolute value).
_TROPICAL_LIM = 23.5
_TEMPERATE_LIM = 55.0
# C3-vs-C4 grass / crop split latitude.
_C4_LIM = 30.0

_FETCH_HINT = (
    "ESA-CCI PFT-Map NetCDF not found at {path}.\n"
    "Place '{name}' (the 300 m P1Y 2010 v2.0.8 PFT map) under {data_dir}\n"
    "(see chains/orchidee/dgvm_stomate/data/real_pools/INDEX.md / download.log)."
)


def _band(abs_lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean (tropical, temperate, boreal) masks from |lat|."""
    tropical = abs_lat < _TROPICAL_LIM
    temperate = (abs_lat >= _TROPICAL_LIM) & (abs_lat < _TEMPERATE_LIM)
    boreal = abs_lat >= _TEMPERATE_LIM
    return tropical, temperate, boreal


def _read_cover_at_land(
    nc_path: Path,
    var: str,
    g: dict[str, Any],
    land_flat_index: np.ndarray,
) -> np.ndarray:
    """Decimate one CCI cover subdataset onto the coarse land vector (0..1).

    Reads ``NETCDF:"<path>":<var>`` with ``Resampling.average`` straight to the
    coarse ``g["nlat"] x g["nlon"]`` grid, flips north-up -> south-up, divides
    the 0-100 % cover by 100, and gathers the chain's land cells.
    """
    import rasterio
    from rasterio.enums import Resampling

    nlat, nlon = g["nlat"], g["nlon"]
    sd = f'NETCDF:"{nc_path}":{var}'
    with rasterio.open(sd) as ds:
        # Average-downsample the full-res int8 raster straight to the coarse grid.
        arr = ds.read(
            1,
            out_shape=(1, nlat, nlon),
            resampling=Resampling.average,
        ).astype(np.float64)
    # CCI is north-up (row 0 = +90 lat); build_grid's lat_c ascends -90 -> +90.
    arr = arr[::-1, :]
    # Guard against any int8 fill leaking through the average (cover is 0-100).
    frac = np.clip(arr, 0.0, 100.0) / 100.0
    return frac.ravel(order="C")[land_flat_index]


def regrid_pft(
    data_dir: str | Path,
    g: dict[str, Any],
    land_flat_index: np.ndarray,
    lat_pts: np.ndarray,
) -> dict[str, Any]:
    """Regrid the CCI PFT map to ORCHIDEE ``veget_max`` on the chain land vector.

    Parameters
    ----------
    data_dir
        Directory holding the CCI ``ESACCI-LC-L4-PFT-Map-300m-P1Y-2010-v2.0.8.nc``
        (typically ``.../data/real_pools/landcover``).
    g
        Grid dict from ``forcing_real.build_grid(res_deg)``.
    land_flat_index, lat_pts
        ``forcing_real._land_index(g)`` outputs: the ordered land-cell flat
        indices (C-row-major into the ``nlat x nlon`` grid) and the parallel
        cell-center latitudes.

    Returns
    -------
    dict
        ``{"veget_max": float64 array of shape (npts, 13)}`` -- each row the 13
        ORCHIDEE PFT area fractions for one land cell, summing to ~1.

    See the module docstring for the (simplified, placeholder) cross-walk.
    """
    data_dir = Path(data_dir)
    nc_path = data_dir / _NC_NAME
    if not nc_path.exists():
        raise FileNotFoundError(
            _FETCH_HINT.format(path=nc_path, name=_NC_NAME, data_dir=data_dir)
        )

    land_flat_index = np.asarray(land_flat_index, dtype=np.int64)
    lat_pts = np.asarray(lat_pts, dtype=np.float64)
    npts = land_flat_index.size

    # Decimate every CCI cover variable onto the land vector (fraction 0..1).
    cover = {
        var: _read_cover_at_land(nc_path, var, g, land_flat_index)
        for var in _COVER_VARS
    }

    abs_lat = np.abs(lat_pts)
    tropical, temperate, boreal = _band(abs_lat)
    is_c4_grass = abs_lat < _C4_LIM  # C4 in the warm latitudes, else C3.

    veget = np.zeros((npts, N_PFT), dtype=np.float64)

    # --- non-vegetated -> PFT0 (bare) -------------------------------------
    for var in _NONVEG_VARS:
        veget[:, 0] += cover[var]

    # --- broadleaf evergreen: TREES-BE + SHRUBS-BE ------------------------
    be = cover["TREES-BE"] + cover["SHRUBS-BE"]
    veget[:, 1] += be * tropical                   # PFT1 tropical BE
    veget[:, 4] += be * (temperate | boreal)       # PFT4 temperate/boreal BE

    # --- broadleaf deciduous: TREES-BD + SHRUBS-BD ------------------------
    bd = cover["TREES-BD"] + cover["SHRUBS-BD"]
    veget[:, 2] += bd * tropical                    # PFT2 tropical raingreen
    veget[:, 5] += bd * temperate                   # PFT5 temperate summergreen
    veget[:, 7] += bd * boreal                      # PFT7 boreal summergreen

    # --- needleleaf evergreen: TREES-NE + SHRUBS-NE -----------------------
    ne = cover["TREES-NE"] + cover["SHRUBS-NE"]
    veget[:, 3] += ne * (tropical | temperate)      # PFT3 temperate NE (+tropics)
    veget[:, 6] += ne * boreal                      # PFT6 boreal NE

    # --- needleleaf deciduous: TREES-ND + SHRUBS-ND -> PFT8 everywhere -----
    nd = cover["TREES-ND"] + cover["SHRUBS-ND"]
    veget[:, 8] += nd                               # PFT8 boreal needleleaf decid.

    # --- natural grass -> C3/C4 by latitude -------------------------------
    gnat = cover["GRASS-NAT"]
    veget[:, 10] += gnat * is_c4_grass              # PFT10 C4 grass
    veget[:, 9] += gnat * (~is_c4_grass)            # PFT9  C3 grass

    # --- managed grass -> agriculture C3/C4 by latitude -------------------
    gman = cover["GRASS-MAN"]
    veget[:, 12] += gman * is_c4_grass              # PFT12 C4 agriculture
    veget[:, 11] += gman * (~is_c4_grass)           # PFT11 C3 agriculture

    # --- renormalize each land cell to sum 1; empty cells -> bare=1 -------
    row_sum = veget.sum(axis=1)
    empty = row_sum <= 0.0
    veget[empty, 0] = 1.0
    row_sum = veget.sum(axis=1)
    veget /= row_sum[:, None]

    return {"veget_max": veget.astype(np.float64)}


# ----------------------------------------------------------------------------
# Importable smoke test
# ----------------------------------------------------------------------------
def _smoke(res_deg: float = 2.0) -> dict[str, Any]:
    """Build veget_max at ``res_deg`` and print validation numbers."""
    from orchidee_dgvm.chain import forcing_real

    data_dir = Path(__file__).resolve().parent / "data" / "real_pools" / "landcover"

    g = forcing_real.build_grid(res_deg)
    land_flat_index, lat_pts, lon_pts = forcing_real._land_index(g)

    out = regrid_pft(data_dir, g, land_flat_index, lat_pts)
    vm = out["veget_max"]
    npts = vm.shape[0]

    print(f"[res_deg={res_deg}] veget_max shape: {vm.shape}  (npts={npts}, PFT={vm.shape[1]})")
    row_sum = vm.sum(axis=1)
    print(f"  row-sum  min={row_sum.min():.12f}  max={row_sum.max():.12f}  "
          f"mean={row_sum.mean():.12f}")

    labels = [
        "0 bare", "1 trop-BE", "2 trop-BD", "3 temp-NE", "4 temp-BE",
        "5 temp-BD", "6 bor-NE", "7 bor-BD", "8 bor-ND",
        "9 C3grass", "10 C4grass", "11 C3agri", "12 C4agri",
    ]
    gmean = vm.mean(axis=0)
    print("  global mean fraction per PFT:")
    for lab, m in zip(labels, gmean):
        print(f"    PFT {lab:>11s}: {m:.4f}")

    # Sanity cells: nearest land cell to a few landmarks.
    def nearest(lat0: float, lon0: float):
        d = (lat_pts - lat0) ** 2 + (lon_pts - lon0) ** 2
        return int(np.argmin(d))

    spots = {
        "Amazon  (-3, -60)": nearest(-3.0, -60.0),
        "Sahara  (23, 13)": nearest(23.0, 13.0),
        "Siberia (63, 100)": nearest(63.0, 100.0),
        "C.Europe(50, 10)": nearest(50.0, 10.0),
    }
    print("  sanity cells (dominant PFTs):")
    for name, idx in spots.items():
        row = vm[idx]
        top = np.argsort(row)[::-1][:3]
        desc = ", ".join(f"{labels[k]}={row[k]:.2f}" for k in top)
        print(f"    {name} @lat={lat_pts[idx]:.1f},lon={lon_pts[idx]:.1f}: {desc}")

    return out


if __name__ == "__main__":
    _smoke(res_deg=2.0)
