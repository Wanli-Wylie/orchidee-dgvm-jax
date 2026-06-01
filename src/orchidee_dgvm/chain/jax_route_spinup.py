"""Atom: ORCHIDEE DGVM-STOMATE chain (JAX) spun up to equilibrium on real climate.

The forward atom ``jax_route_real`` runs the chain for a single model day; its
biomass map is near-uniform because prognostic state is synthetic-init and one
``route_chain`` call = one model day (channel doc 05 §5). This atom removes that
limitation: it iterates the chain to a STEADY STATE under constant real-climate
forcing, then lands the equilibrium state for mapping plus the relaxation
TRAJECTORY for a time-series plot.

How the loop closes
-------------------
``shared_state.md`` §3-§4: the chain is shape-preserving — ``route_chain`` takes
a dict of the 32 ChainState fields and returns ``stage_08_cover`` as a dict of
the *same* 32 fields, shapes, and dtypes. So ``out["stage_08_cover"]`` is a valid
entry ``state`` for the next call; feeding cover -> entry closes the loop with no
glue. ``route_chain`` re-snapshots ``veget_cov_max_old`` from the incoming state
each call, so per-day donor weighting stays correct across iterations.

Timestep
--------
One ``route_chain`` call = one model day (``jax_route._DT = 1.0`` day; establish
applies ``dt/one_year`` internally). So one model year = 365 calls; equilibrium
is reached over many model years. The forcing is a STATIC annual climatology, so
the system relaxes to a deterministic fixed point — which is exactly why the
relaxation trajectory (not flat post-equilibrium years) is the temporal
deliverable here.

Climate sensitivity caveat
--------------------------
This chain is the DGVM vegetation-dynamics part only (fire/kill/gap/light/
establish/crown/cover); it has NO photosynthesis/NPP module (``gpp_daily`` /
``npp_longterm`` are prescribed synthetic state, not computed from radiation).
Real climate enters only through the establishment gate (``precip_annual``,
``gdd0``), gap cold-mortality (``t2m_min_daily``), and fire (``t2m_daily``). The
equilibrium signals genuinely forced by real climate are vegetation STRUCTURE
(``ind``, ``PFTpresent``, ``veget_cov_max``, establishment), not biomass/carbon.

Convergence
-----------
Year-over-year relative change of two global scalars — total ``ind`` and total
``veget_cov_max`` — must both fall below ``conv_tol`` (after ``min_years``); a
hard ``max_years`` cap bounds cost. Non-finite state aborts loudly. ``converged``
is recorded in the trajectory so a run that hit the cap without converging is
never read as a clean equilibrium.

Prerequisite: WorldClim tiles (or a prebuilt forcing npz) in ``data_dir`` —
see ``forcing_real.load_or_build``, which raises with the fetch recipe if absent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orchidee_dgvm.chain.jax_route import route_chain
from orchidee_dgvm.chain.jax_route_real import build_real_inputs


def _global_totals(state: dict[str, Any]) -> tuple[float, float, float]:
    """Three global scalars from a ChainState dict: (sum ind, sum veget_cov_max,
    sum live biomass carbon). Used for convergence + the trajectory trace."""
    total_ind = float(np.asarray(state["ind"]).sum())
    total_cover = float(np.asarray(state["veget_cov_max"]).sum())
    bm = np.asarray(state["biomass"])
    total_biomass_c = float(bm[..., 0].sum())
    return total_ind, total_cover, total_biomass_c


def run(
    seed: int = 0,
    res_deg: float = 2.0,
    treat_expansion: bool = False,
    max_years: int = 200,
    min_years: int = 5,
    conv_tol: float = 1e-4,
    data_dir: str | None = None,
) -> dict[str, Any]:
    """Spin the chain up to equilibrium on real climate; land state + trajectory.

    Returns the same 10 stage snapshots as ``jax_route_real`` (``entry`` + 9
    stages) — but for the FINAL (equilibrium) model day — plus the ``grid``
    sidecar and a ``trajectory`` dict (1-D arrays over model years).

    ``max_years`` caps the number of model years (each = 365 ``route_chain``
    calls); the loop stops early once both global ``ind`` and ``veget_cov_max``
    change by less than ``conv_tol`` year-over-year, but never before
    ``min_years``. The equilibrium stage dict is the last day's full
    ``route_chain`` output, so the establishment delta
    (``stage_06_establish`` − ``stage_05_kill_light``) maps the steady
    establishment flux.
    """
    state, chain_inputs, grid = build_real_inputs(
        seed=seed, res_deg=res_deg, treat_expansion=treat_expansion,
        data_dir=data_dir,
    )
    te = bool(treat_expansion)
    days_per_year = 365
    max_years = int(max_years)
    min_years = int(min_years)
    conv_tol = float(conv_tol)

    years: list[int] = []
    total_ind: list[float] = []
    total_cover: list[float] = []
    total_biomass: list[float] = []
    rel_change: list[float] = []

    prev: tuple[float, float, float] | None = None
    converged = False
    out: dict[str, Any] | None = None

    for year in range(max_years):
        for _ in range(days_per_year):
            out = route_chain(state, chain_inputs, treat_expansion=te)
            state = out["stage_08_cover"]

        ti, tc, tb = _global_totals(state)
        if not (np.isfinite(ti) and np.isfinite(tc) and np.isfinite(tb)):
            raise FloatingPointError(
                f"non-finite global state at model year {year + 1} "
                f"(total_ind={ti}, total_veget_cov_max={tc}, total_biomass_c={tb}); "
                f"the spin-up diverged — inspect entry seed / forcing."
            )

        if prev is None:
            rel = float("inf")
        else:
            pi, pc, _ = prev
            rel = max(abs(ti - pi) / (abs(pi) + 1e-30),
                      abs(tc - pc) / (abs(pc) + 1e-30))

        years.append(year + 1)
        total_ind.append(ti)
        total_cover.append(tc)
        total_biomass.append(tb)
        rel_change.append(rel)
        prev = (ti, tc, tb)

        if (year + 1) >= min_years and rel < conv_tol:
            converged = True
            break

    assert out is not None  # max_years >= 1 guarantees at least one model year

    out["grid"] = grid
    out["trajectory"] = {
        "model_year": np.asarray(years, dtype=np.int64),
        "total_ind": np.asarray(total_ind, dtype=np.float64),
        "total_veget_cov_max": np.asarray(total_cover, dtype=np.float64),
        "total_biomass_c": np.asarray(total_biomass, dtype=np.float64),
        "rel_change": np.asarray(rel_change, dtype=np.float64),
        "converged": np.int64(1 if converged else 0),
        "converged_at_year": np.int64(years[-1] if converged else -1),
        "n_years_run": np.int64(len(years)),
        "days_per_year": np.int64(days_per_year),
        "conv_tol": np.float64(conv_tol),
        "min_years": np.int64(min_years),
        "max_years": np.int64(max_years),
    }
    return out
