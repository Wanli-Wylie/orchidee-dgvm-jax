"""ORCHIDEE DGVM forward model on real climate — a single model step.

Assembles the initial state + boundary forcings via
:func:`orchidee_dgvm.dynamics.setup.build_real_inputs` (the synthetic seeded
defaults, with the observable WorldClim forcings — and optionally the
observational carbon pools — overlaid), then runs one ``step``. The lat/lon
``grid`` sidecar rides in the return for mapping; it is never a state field.
"""

from __future__ import annotations

from typing import Any

from orchidee_dgvm.dynamics.setup import build_real_inputs
from orchidee_dgvm.dynamics.step import step


def run(
    seed: int = 0,
    res_deg: float = 2.0,
    treat_expansion: bool = False,
    data_dir: str | None = None,
    real_pools: bool = False,
    pools_dir: str | None = None,
) -> dict[str, Any]:
    """Drive the composition on real WorldClim climate for one model step.

    Returns the final 32-field ``ChainState`` (after the 9-stage ``step``) plus a
    ``grid`` sidecar (lat/lon edges + per-cell coordinates + land index) for
    mapping. ``res_deg`` sets the global grid (2.0 -> ~5391 land cells); ``npts``
    is derived from the land mask. With ``real_pools=True`` the observational
    carbon pools are overlaid as well. For the equilibrium spin-up that iterates
    this to a steady state, see ``spinup.py``.
    """
    state, forcings, grid = build_real_inputs(
        seed=seed, res_deg=res_deg, treat_expansion=treat_expansion,
        data_dir=data_dir, real_pools=real_pools, pools_dir=pools_dir,
    )
    out = step(state, forcings, treat_expansion=bool(treat_expansion))
    out["grid"] = grid
    return out
