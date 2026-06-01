"""Atom: ORCHIDEE DGVM-STOMATE dynamics (JAX) as a forward model on real climate.

Builds the synthetic initial state + boundary forcings, OVERWRITES only the 5
observable forcings with WorldClim-derived arrays (shape/dtype asserted), and
routes through ``step`` — the pure-composition step.

This is a FORWARD run. Coordinates ride in the returned ``grid`` output,
never in a schema.

Prerequisite: WorldClim tiles (or a prebuilt forcing npz) in ``data_dir``
(default ``data/``). See ``forcing_real.py`` — its ``load_or_build``
raises with the fetch recipe if absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.dynamics import forcing_real
from orchidee_dgvm.dynamics import pools_real
from orchidee_dgvm.dynamics.step import (
    _entry_to_routing_dict,
    step,
)
from orchidee_dgvm.dynamics.state import (
    default_forcings,
    default_initial_state,
)

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

# The observable forcings overwritten with real data. Everything else in the
# entry state + boundary forcings stays synthetic-seeded (see channel doc 05 §3).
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

    Returns ``(state, chain_inputs, grid)``:

    * ``state`` — the synthetic-seeded entry routing dict (32 ChainState
      fields, float64; bools as 0.0/1.0), ready for ``step``.
    * ``chain_inputs`` — the synthetic boundary forcings with ONLY the 5
      observable real ports (``precip_annual``, ``gdd0``, ``t2m_daily``,
      ``t2m_min_daily``, ``resolution``) overwritten by WorldClim-derived
      arrays, under exact shape+dtype parity assertions (a mismatch raises,
      never silently broadcasts).
    * ``grid`` — the lat/lon sidecar (edges + per-cell coordinates + land
      index). Analysis-layer only; never a schema field — it rides as a
      landed ``grid`` npz.

    Shared by the single-day forward atom (``run`` below) and the spin-up
    atom (``spinup.py``); both call ``step`` on this exact setup.
    """
    ddir = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
    forc = forcing_real.load_or_build(ddir, float(res_deg))
    npts = int(np.asarray(forc["land_flat_index"]).size)

    entry = default_initial_state(
        seed=int(seed), npts=npts, treat_expansion=bool(treat_expansion),
    )
    state = _entry_to_routing_dict(entry)
    chain_inputs = default_forcings(seed=int(seed), npts=npts)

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
        synth = np.asarray(chain_inputs[port])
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
        chain_inputs[port] = real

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
    return state, chain_inputs, grid


def run(
    seed: int = 0,
    res_deg: float = 2.0,
    treat_expansion: bool = False,
    data_dir: str | None = None,
    real_pools: bool = False,
    pools_dir: str | None = None,
) -> dict[str, Any]:
    """Drive the DGVM-STOMATE composition on real WorldClim climate — a single model day.

    Returns the final ChainState (32 fields, keyed by ``_STATE_FIELDS`` names)
    plus a ``grid`` sidecar dict (lat/lon edges + per-cell coordinates + the
    land index).

    ``res_deg`` sets the global grid (2.0 → 90×180, ~5391 land cells); ``npts``
    is derived from the grid's land mask, not a free axis. ``treat_expansion``
    defaults to ``False`` — it skips establish's per-cell Python expansion loop
    (which ``jax.jit`` unrolls) and moots the geographically-wrong synthetic
    ``neighbours`` stencil.

    This is one ``step`` call = one model day. For the equilibrium (spin-up)
    experiment that iterates this to a steady state, see ``spinup.py``.
    """
    state, chain_inputs, grid = build_real_inputs(
        seed=seed, res_deg=res_deg, treat_expansion=treat_expansion,
        data_dir=data_dir, real_pools=real_pools, pools_dir=pools_dir,
    )
    out = step(state, chain_inputs, treat_expansion=bool(treat_expansion))
    out["grid"] = grid
    return out
