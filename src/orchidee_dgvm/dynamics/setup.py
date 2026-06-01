"""Run setup: assemble the model's initial state, boundary forcings, and grid.

The *initialization* step shared by the experiment drivers. It takes the
synthetic, seeded defaults from ``dynamics.state`` (``default_initial_state`` +
``default_forcings``) and overlays real observations from
``orchidee_dgvm.preprocessing``:

  * the 5 observable climate forcings (``precip_annual``, ``gdd0``,
    ``t2m_daily``, ``t2m_min_daily``, ``resolution``) from WorldClim — always;
  * the 4 carbon pools (``biomass``, ``carbon``, ``npp_longterm``,
    ``veget_cov_max``) from the observational pool stack — optionally
    (``real_pools=True``).

Overlays assert exact shape+dtype parity with the synthetic ports — a mismatch
raises, never silently broadcasts. The ``(state, forcings)`` pair it returns is
exactly what ``dynamics.step`` / ``dynamics.integrate`` consume; the ``grid``
sidecar is analysis-layer only (lat/lon coords for mapping), never a schema field.

This is the single place the model is wired to real data; both ``forward`` and
``spinup`` call it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.preprocessing import forcing_real
from orchidee_dgvm.preprocessing import pools_real
from orchidee_dgvm.dynamics.step import _entry_to_routing_dict
from orchidee_dgvm.dynamics.state import (
    default_forcings,
    default_initial_state,
)

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

# The observable forcings overwritten with real data. Everything else in the
# initial state + boundary forcings stays synthetic-seeded.
_REAL_PORTS = ("precip_annual", "gdd0", "t2m_daily", "t2m_min_daily", "resolution")


def build_real_inputs(
    seed: int = 0,
    res_deg: float = 2.0,
    treat_expansion: bool = False,
    data_dir: str | None = None,
    real_pools: bool = False,
    pools_dir: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build the initial state, boundary forcings, and grid sidecar.

    Returns ``(state, forcings, grid)``:

    * ``state`` — the synthetic-seeded initial routing dict (32 ChainState
      fields, float64; bools as 0.0/1.0), ready for ``step`` / ``integrate``.
    * ``forcings`` — the synthetic boundary forcings with ONLY the 5 observable
      real ports (``precip_annual``, ``gdd0``, ``t2m_daily``, ``t2m_min_daily``,
      ``resolution``) overwritten by WorldClim-derived arrays, under exact
      shape+dtype parity assertions (a mismatch raises, never silently
      broadcasts).
    * ``grid`` — the lat/lon sidecar (edges + per-cell coordinates + land
      index). Analysis-layer only; never a schema field — it rides as a landed
      ``grid`` npz.
    """
    ddir = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
    forc = forcing_real.load_or_build(ddir, float(res_deg))
    npts = int(np.asarray(forc["land_flat_index"]).size)

    entry = default_initial_state(
        seed=int(seed), npts=npts, treat_expansion=bool(treat_expansion),
    )
    state = _entry_to_routing_dict(entry)
    forcings = default_forcings(seed=int(seed), npts=npts)

    # Optionally overwrite the synthetic carbon pools with observation-derived
    # values (biomass, soil carbon, NPP, veget_cov_max), built on the SAME land
    # vector. The pools npz is keyed by res_deg, so npts parity is guaranteed;
    # inject_real_pools asserts exact shape parity (never silently broadcasts).
    if real_pools:
        pdir = Path(pools_dir) if pools_dir is not None else ddir / "real_pools"
        pools = pools_real.load_or_build(pdir, float(res_deg))
        state = pools_real.inject_real_pools(state, pools)

    # Overwrite ONLY the real forcings, asserting exact shape+dtype parity with
    # the synthetic ports (a mismatch must raise, never silently broadcast).
    for port in _REAL_PORTS:
        synth = np.asarray(forcings[port])
        real = np.asarray(forc[port], dtype=np.float64)
        if real.shape != synth.shape:
            raise ValueError(
                f"real forcing {port!r} shape {real.shape} != synthetic "
                f"{synth.shape} (npts={npts}); rebuild forcings for res_deg={res_deg}."
            )
        if real.dtype != synth.dtype:
            raise ValueError(
                f"real forcing {port!r} dtype {real.dtype} != synthetic {synth.dtype}."
            )
        forcings[port] = real

    # grid sidecar (analysis-layer; NOT a schema field) — lands as one npz.
    grid = {
        "land_flat_index": np.asarray(forc["land_flat_index"], dtype=np.int64),
        "lat_pts": np.asarray(forc["lat_pts"], dtype=np.float64),
        "lon_pts": np.asarray(forc["lon_pts"], dtype=np.float64),
        "lat_e": np.asarray(forc["lat_e"], dtype=np.float64),
        "lon_e": np.asarray(forc["lon_e"], dtype=np.float64),
        "nlat": np.int64(forc["nlat"]),
        "nlon": np.int64(forc["nlon"]),
        "res_deg": np.float64(forc["res_deg"]),
    }
    return state, forcings, grid
