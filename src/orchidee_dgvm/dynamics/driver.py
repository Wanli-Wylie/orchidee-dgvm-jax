"""Experiment driver: run the DGVM-STOMATE composition on real climate.

One entry point, ``run``, for both experiments — a forward run and a spin-up are
the *same* driver under two stopping rules, so they are merged here rather than
split across modules:

  * ``run(...)``                      — advance ``days`` model days (default 1):
                                        a forward run on real boundary conditions.
  * ``run(..., until_converged=True)``— loop model years until the vegetation
                                        structure reaches a steady state under
                                        the (static) real-climate forcing, and
                                        return the relaxation trajectory.

The driver wires three things and owns the time loop:

  1. ``setup.make_inputs`` — assemble the initial state + boundary forcings
     (synthetic seeded defaults, with the observable WorldClim climate — and
     optionally the observational carbon pools — overlaid);
  2. ``step`` — the model: advance the ModelState one model day;
  3. the loop over ``step`` (here), with the convergence test for spin-up.

Timestep & convergence
----------------------
One ``step`` call = one model day (establish reads ``dt / one_year`` internally,
so a per-day call applies 1/365 of the annual rate); one model year = 365 steps.
``step`` is shape-preserving — it returns the same 32-field ModelState it took —
so feeding its output back in closes the loop with no glue. Under a STATIC annual
climatology the system relaxes to a deterministic fixed point; ``until_converged``
stops once the year-over-year relative change of two global scalars (total ``ind``
and total ``veget_cov_max``) both fall below ``conv_tol`` (after ``min_years``),
capped at ``max_years``. Non-finite state aborts loudly; ``converged`` is recorded
so a run that hit the cap is never read as a clean equilibrium.

Climate-sensitivity caveat
--------------------------
The composition is vegetation dynamics only (fire/kill/gap/light/establish/crown/
cover); it has NO photosynthesis/NPP module (``gpp_daily`` / ``npp_longterm`` are
prescribed state, not computed from radiation). Real climate enters only through
the establishment gate (``precip_annual``, ``gdd0``), gap cold-mortality
(``t2m_min_daily``), and fire (``t2m_daily``). The signals genuinely forced by
real climate are vegetation STRUCTURE (``ind``, ``PFTpresent``, ``veget_cov_max``,
establishment), not biomass/carbon.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orchidee_dgvm.dynamics.setup import make_inputs
from orchidee_dgvm.dynamics.step import step


def _global_totals(state: dict[str, Any]) -> tuple[float, float, float]:
    """Three global scalars from a ModelState dict: (sum ind, sum veget_cov_max,
    sum live biomass carbon). Used for the convergence test and the trajectory."""
    total_ind = float(np.asarray(state["ind"]).sum())
    total_cover = float(np.asarray(state["veget_cov_max"]).sum())
    total_biomass_c = float(np.asarray(state["biomass"])[..., 0].sum())
    return total_ind, total_cover, total_biomass_c


def run(
    seed: int = 0,
    res_deg: float = 2.0,
    treat_expansion: bool = False,
    data_dir: str | None = None,
    real_pools: bool = False,
    pools_dir: str | None = None,
    *,
    until_converged: bool = False,
    days: int = 1,
    max_years: int = 200,
    min_years: int = 5,
    conv_tol: float = 1e-4,
    days_per_year: int = 365,
) -> dict[str, Any]:
    """Run the composition on real WorldClim climate; return the final state.

    Returns the final 32-field ModelState (keyed by field name) plus a ``grid``
    sidecar (lat/lon edges + per-cell coordinates + land index) for mapping. With
    ``until_converged=True`` it additionally returns a ``trajectory`` dict (1-D
    per-year arrays + convergence flags).

    Two modes:

    * **forward** (default) — advance ``days`` model days (``days=1`` → a single
      model day).
    * **spin-up** (``until_converged=True``) — loop model years (each
      ``days_per_year`` steps) until both global ``ind`` and ``veget_cov_max``
      change by less than ``conv_tol`` year-over-year, never before ``min_years``,
      never past ``max_years``.

    ``res_deg`` sets the global grid (2.0 → 90×180, ~5391 land cells); ``npts``
    is derived from the land mask. ``treat_expansion`` defaults to ``False`` — it
    skips establish's per-cell Python expansion loop (which ``jax.jit`` unrolls)
    and moots the geographically-wrong synthetic ``neighbours`` stencil.
    ``real_pools=True`` overlays observation-derived carbon pools (see
    ``setup.make_inputs``).
    """
    state, forcings, grid = make_inputs(
        seed=seed, res_deg=res_deg, treat_expansion=treat_expansion,
        data_dir=data_dir, real_pools=real_pools, pools_dir=pools_dir,
    )
    te = bool(treat_expansion)

    # ---- forward: a fixed number of model days -------------------------
    if not until_converged:
        for _ in range(int(days)):
            state = step(state, forcings, treat_expansion=te)
        out = dict(state)
        out["grid"] = grid
        return out

    # ---- spin-up: loop model years until equilibrium -------------------
    days_per_year = int(days_per_year)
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

    for year in range(max_years):
        for _ in range(days_per_year):
            state = step(state, forcings, treat_expansion=te)

        ti, tc, tb = _global_totals(state)
        if not (np.isfinite(ti) and np.isfinite(tc) and np.isfinite(tb)):
            raise FloatingPointError(
                f"non-finite global state at model year {year + 1} "
                f"(total_ind={ti}, total_veget_cov_max={tc}, total_biomass_c={tb}); "
                f"the spin-up diverged — inspect seed / forcing."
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

    out = dict(state)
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
