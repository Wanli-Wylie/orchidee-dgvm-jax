"""Real-data POOL builder for the ORCHIDEE DGVM-STOMATE carbon chain.

The pool/driver analogue of ``forcing_real.py``: a committed, reproducible
prerequisite that turns the downloaded observational rasters into the chain's
prognostic *carbon* state, on the SAME 1°/2° land vector the climate forcings
use. The recipe is committed; the raw bytes (~8.7 GB) are git-ignored under
``data/real_pools/`` (see ``research/orchidee-real-carbon-cycle/04-data-acquisition.md``).

It is the "coordination" module of the pipeline: it drives the three
format-specific regridders, **maps** the regridded totals onto ChainState pool
arrays, and **materializes** ``real_pools_<res>deg.npz`` (model-ready pools +
the raw regridded totals + grid coordinates + a provenance sidecar). The remote
machine runs this itself (``uv sync`` gives it rasterio/pyhdf/pyproj natively);
the laptop authors and smoke-tests it.

Pipeline (all aligned to ``forcing_real.build_grid(res_deg)`` + ``_land_index``):

    biomass GeoTIFF  ─┐
    soil-C  GeoTIFF  ─┤ regrid → totals (gC/m², gC/m²/yr, veget_max) ─┐
    MOD17   HDF4     ─┤                                               ├─ map → pools ─ materialize
    CCI-PFT NetCDF   ─┘                                               ┘

The four ChainState pool fields produced (shapes from ``sampler.py``):

    biomass        (npts, nvm=13, nparts=8, nelements=1)   gC/m²
    carbon         (npts, ncarb=3, nvm=13)                 gC/m²  (soil; unusual axis order)
    npp_longterm   (npts, nvm=13)                          gC/m²/yr
    veget_cov_max  (npts, nvm=13)                          fraction (rows ~sum 1)

CALIBRATION NOTE (placeholders — see memo 05). The observations give *totals*;
the model needs *partitions* the data does not carry. These are documented
modeling assumptions, to be refined (and ideally settled by a short spin-up
once the carbon-cycle operators land), NOT measurements:
  * 8-part biomass allometric split  (``_BIOMASS_PART_FRAC``)
  * 3-pool soil-carbon split          (``_SOIL_POOL_FRAC``)
  * per-PFT broadcast of cell NPP and soil-C density
The CCI→ORCHIDEE PFT cross-walk is itself a documented placeholder
(``_pools_regrid_pft``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.chain import forcing_real
from orchidee_dgvm.chain import (
    _pools_regrid_geotiff as _geotiff,
    _pools_regrid_npp as _npp,
    _pools_regrid_pft as _pft,
)

# Dimensional constants (must match sampler.py).
NVM = 13
NPARTS = 8
NELEMENTS = 1
NCARB = 3
ICARBON = 0

_DEFAULT_POOLS_DIR = Path(__file__).resolve().parent / "data" / "real_pools"

# The 4 ChainState fields this module overwrites with observation-derived values.
REAL_POOL_FIELDS = ("biomass", "carbon", "npp_longterm", "veget_cov_max")

# --- Placeholder partitions (modeling assumptions; see CALIBRATION NOTE) -----

# 8-part allometric split of live biomass C. ORCHIDEE nparts order:
# leaf, sap_above, sap_below, heart_above, heart_below, root, fruit, carbres.
_BIOMASS_PART_FRAC = np.array(
    [0.03, 0.10, 0.04, 0.45, 0.18, 0.15, 0.01, 0.04], dtype=np.float64
)
assert _BIOMASS_PART_FRAC.size == NPARTS
assert abs(_BIOMASS_PART_FRAC.sum() - 1.0) < 1e-12

# 3-pool soil-C split: active / slow / passive (CENTURY-like turnover tiers).
_SOIL_POOL_FRAC = np.array([0.02, 0.28, 0.70], dtype=np.float64)
assert _SOIL_POOL_FRAC.size == NCARB
assert abs(_SOIL_POOL_FRAC.sum() - 1.0) < 1e-12


def _cache_path(pools_dir: Path, res_deg: float) -> Path:
    return Path(pools_dir) / f"real_pools_{res_deg:g}deg.npz"


def _map_to_pools(totals: dict[str, np.ndarray], npts: int) -> dict[str, np.ndarray]:
    """Map regridded per-cell totals onto the 4 ChainState pool arrays.

    See the CALIBRATION NOTE: the splits here are placeholders, not data.
    """
    veget_max = np.asarray(totals["veget_max"], dtype=np.float64)        # (npts, 13)
    total_live_c = np.asarray(totals["total_live_c"], dtype=np.float64)  # (npts,)
    soc_total = np.asarray(totals["soc_total"], dtype=np.float64)        # (npts,)
    npp = np.asarray(totals["npp"], dtype=np.float64)                    # (npts,)

    # --- veget_cov_max: the PFT fractions, verbatim.
    veget_cov_max = veget_max.copy()

    # --- npp_longterm (npts,13): broadcast the cell NPP to each PFT column.
    npp_longterm = np.broadcast_to(npp[:, None], (npts, NVM)).astype(np.float64).copy()

    # --- biomass (npts,13,8,1): distribute cell live C across VEGETATED PFTs by
    #     veget_max (bare PFT0 gets none; conserves the cell total), then split by
    #     the 8-part allometric fractions.
    w = veget_max.copy()
    w[:, 0] = 0.0                                   # exclude bare soil
    wsum = w.sum(axis=1, keepdims=True)             # (npts,1)
    frac = np.divide(w, wsum, out=np.zeros_like(w), where=wsum > 0)   # (npts,13)
    bio_per_pft = total_live_c[:, None] * frac      # (npts,13) gC/m²
    biomass = (
        bio_per_pft[:, :, None, None]
        * _BIOMASS_PART_FRAC[None, None, :, None]
    ).astype(np.float64)                            # (npts,13,8,1)

    # --- carbon (npts,3,13): soil-C density broadcast to each PFT column, split
    #     into active/slow/passive. Axis order is (npts, ncarb, nvm) per sampler.
    carbon = (
        soc_total[:, None, None]
        * _SOIL_POOL_FRAC[None, :, None]
        * np.ones((1, 1, NVM))
    ).astype(np.float64)                            # (npts,3,13)

    pools = {
        "biomass": biomass,
        "carbon": carbon,
        "npp_longterm": npp_longterm,
        "veget_cov_max": veget_cov_max,
    }
    # shape contract (must match sampler.py / the routing dict)
    assert pools["biomass"].shape == (npts, NVM, NPARTS, NELEMENTS)
    assert pools["carbon"].shape == (npts, NCARB, NVM)
    assert pools["npp_longterm"].shape == (npts, NVM)
    assert pools["veget_cov_max"].shape == (npts, NVM)
    return pools


def _provenance() -> dict[str, Any]:
    return {
        "sources": {
            "biomass": "Spawn & Gibbs 2020 (ORNL DAAC 1763), Mg C/ha -> gC/m²",
            "soil_carbon": "SoilGrids 2.0 OCS 0-30cm (ISRIC), t/ha -> gC/m²",
            "npp": "MODIS MOD17A3HGF v061 (LP DAAC) 2020, kgC/m²/yr -> gC/m²/yr",
            "pft": "ESA CCI 300m PFT v2.0.8 (Harper 2023) -> ORCHIDEE 13 PFTs",
        },
        "placeholders": {
            "biomass_part_frac": _BIOMASS_PART_FRAC.tolist(),
            "soil_pool_frac": _SOIL_POOL_FRAC.tolist(),
            "notes": (
                "8-part biomass split, 3-pool soil split, per-PFT NPP/soil "
                "broadcast, and the CCI->ORCHIDEE PFT cross-walk are modeling "
                "placeholders (memo 05), not measurements."
            ),
        },
    }


def build_real_pools(
    pools_dir: str | Path | None = None,
    res_deg: float = 1.0,
    materialize: bool = True,
) -> dict[str, Any]:
    """Regrid the observational rasters, map to ChainState pools, materialize.

    ``pools_dir`` holds the ``biomass/``, ``soilgrids/``, ``mod17/``,
    ``landcover/`` subfolders (default ``data/real_pools/``). Returns a dict of
    the 4 pool arrays + the raw regridded totals + grid coordinates. When
    ``materialize`` is True, caches ``real_pools_<res>deg.npz`` and writes a
    ``.provenance.json`` sidecar beside it.
    """
    pdir = Path(pools_dir) if pools_dir is not None else _DEFAULT_POOLS_DIR
    for sub in ("biomass", "soilgrids", "mod17", "landcover"):
        if not (pdir / sub).is_dir():
            raise FileNotFoundError(
                f"real-pool data subdir not found: {pdir / sub}\n"
                "Fetch with research/orchidee-real-carbon-cycle/download_pools.sh "
                "(or unzip the data bundle so files land under data/real_pools/)."
            )

    g = forcing_real.build_grid(res_deg)
    land_flat_index, lat_pts, lon_pts = forcing_real._land_index(g)
    npts = int(land_flat_index.size)

    # --- regrid (each helper lazy-imports its heavy geo dep) ---
    totals: dict[str, np.ndarray] = {}
    totals.update(_geotiff.regrid_biomass_carbon(pdir / "biomass", g, land_flat_index))
    totals.update(_geotiff.regrid_soil_carbon(pdir / "soilgrids", g, land_flat_index))
    totals.update(_npp.regrid_npp(pdir / "mod17", g, land_flat_index))
    totals.update(_pft.regrid_pft(pdir / "landcover", g, land_flat_index, lat_pts))

    pools = _map_to_pools(totals, npts)

    result: dict[str, Any] = {
        **pools,
        # raw regridded totals (inspectable / reusable)
        "agb_c": totals["agb_c"], "bgb_c": totals["bgb_c"],
        "total_live_c": totals["total_live_c"], "soc_total": totals["soc_total"],
        "npp": totals["npp"], "veget_max": totals["veget_max"],
        # grid sidecar (same convention as forcing_real)
        "land_flat_index": land_flat_index.astype(np.int64),
        "lat_pts": lat_pts.astype(np.float64), "lon_pts": lon_pts.astype(np.float64),
        "lat_e": g["lat_e"].astype(np.float64), "lon_e": g["lon_e"].astype(np.float64),
        "nlat": np.int64(g["nlat"]), "nlon": np.int64(g["nlon"]),
        "res_deg": np.float64(res_deg), "npts": np.int64(npts),
    }

    if materialize:
        pdir.mkdir(parents=True, exist_ok=True)
        cache = _cache_path(pdir, res_deg)
        np.savez(cache, **{k: np.asarray(v) for k, v in result.items()})
        cache.with_suffix(".provenance.json").write_text(
            json.dumps(_provenance(), indent=2)
        )
    return result


def load_or_build(
    pools_dir: str | Path | None = None, res_deg: float = 1.0
) -> dict[str, Any]:
    """Return the pool dict: load ``real_pools_<res>deg.npz`` if cached, else build."""
    pdir = Path(pools_dir) if pools_dir is not None else _DEFAULT_POOLS_DIR
    cache = _cache_path(pdir, res_deg)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return build_real_pools(pdir, res_deg)


def inject_real_pools(
    state: dict[str, Any], pools: dict[str, Any]
) -> dict[str, Any]:
    """Overwrite the chain entry ``state`` carbon pools with real values, in place.

    ``state`` is a routing dict (post ``_entry_to_routing_dict``), float64, keyed
    by the 32 ChainState field names. Replaces the 4 ``REAL_POOL_FIELDS`` under
    exact shape parity (a mismatch raises, never silently broadcasts), exactly as
    ``build_real_inputs`` does for the climate forcings.
    """
    for field in REAL_POOL_FIELDS:
        if field not in state:
            raise KeyError(f"state is missing ChainState field {field!r}")
        synth = np.asarray(state[field])
        real = np.asarray(pools[field], dtype=np.float64)
        if real.shape != synth.shape:
            raise ValueError(
                f"real pool {field!r} shape {real.shape} != entry-state "
                f"{synth.shape}; rebuild pools for this res_deg."
            )
        state[field] = real
    return state


if __name__ == "__main__":
    import sys

    res = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    r = build_real_pools(res_deg=res, materialize=True)
    npts = int(r["npts"])
    print(f"built real pools: res_deg={res} npts={npts}")
    for f in REAL_POOL_FIELDS:
        a = r[f]
        print(f"  {f:14s} shape={a.shape} finite%={100*np.isfinite(a).mean():.1f} "
              f"min={a.min():.3g} max={a.max():.3g} mean={a.mean():.3g}")
    vc = r["veget_cov_max"]
    print(f"  veget rows sum: min={vc.sum(1).min():.4f} max={vc.sum(1).max():.4f}")
