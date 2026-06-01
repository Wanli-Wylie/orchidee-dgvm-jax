"""Geospatial map analysis for the DGVM-STOMATE chain forward run.

Stateless functions over the artifacts landed by the
``orchidee-dgvm-stomate-chain-realforce-forward`` Execution. Per
``framework/docs/analysis.md``, plotting is an analysis concern: the field
choice and reduction are ARGUMENTS here, never schema fields, and coordinates
ride in the landed ``grid`` artifact — the schema stays coordinate-free.

Pattern (cf. analysis.md): paths in, data out; the only side effect is the PNG
a caller explicitly asks ``plot_global`` (or ``render_forward_maps``) to write.

Example::

    from orchidee_dgvm.framework.schemas import Run
    from orchidee_dgvm.analysis.geomap import render_forward_maps

    run = Run.model_validate_json(open("runs/<name>/run.json").read())
    pngs = render_forward_maps(
        run, "orchidee-dgvm-stomate-chain-realforce-forward", "jax_real",
        out_dir="runs/<name>/maps",
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.framework.analysis import load_artifact
from orchidee_dgvm.framework.schemas import Run


# --- field reductions: (stage dict-of-arrays) -> one scalar per npts cell ---


def total_biomass(stage: dict[str, Any]) -> np.ndarray:
    """Total live biomass carbon per cell: sum over PFT and the 8 parts.

    ``biomass`` is ``(npts, nvm, nparts, nelements)``; element 0 is carbon.
    """
    bm = np.asarray(stage["biomass"])
    return bm[..., 0].reshape(bm.shape[0], -1).sum(axis=1)


def establishment_delta(stage_establish: dict[str, Any],
                        stage_prev: dict[str, Any]) -> np.ndarray:
    """Individuals established this step: ``(establish - preceding)`` ``ind``,
    summed over PFT.

    Diffed against the IMMEDIATELY PRECEDING stage (``stage_05_kill_light``),
    not ``entry`` — otherwise fire/kill/gap/light mortality (net-negative)
    contaminates the signal (channel doc 05 §4). Establish only adds
    individuals, so this is >= 0 and is zero exactly where the real-climate
    establishment gate (precip >= 100 mm & gdd0 >= 150 degC.d) fails.
    """
    a = np.asarray(stage_establish["ind"])
    b = np.asarray(stage_prev["ind"])
    return (a - b).sum(axis=1)


def vegcover_total(stage: dict[str, Any]) -> np.ndarray:
    """Total vegetation cover fraction per cell: sum ``veget_cov_max`` over PFT.

    ``veget_cov_max`` is ``(npts, nvm)``. The DGVM keeps the per-PFT max-cover
    fractions; their sum is the cell's vegetated fraction.
    """
    return np.asarray(stage["veget_cov_max"]).sum(axis=1)


def dominant_pft(stage: dict[str, Any], *, min_cover: float = 1e-6) -> np.ndarray:
    """Index of the PFT with the largest ``veget_cov_max`` per cell.

    ``(npts,)`` float array; cells whose total cover is below ``min_cover`` are
    NaN (no meaningful dominant PFT — they map as bare ocean-grey).
    """
    vcm = np.asarray(stage["veget_cov_max"])
    arg = vcm.argmax(axis=1).astype(float)
    return np.where(vcm.sum(axis=1) < min_cover, np.nan, arg)


def total_ind(stage: dict[str, Any]) -> np.ndarray:
    """Total individual density per cell: sum ``ind`` over PFT. ``(npts,)``."""
    return np.asarray(stage["ind"]).sum(axis=1)


def scatter_to_grid(values_npts: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    """``(npts,)`` -> ``(nlat, nlon)`` with NaN off-land, via the grid sidecar."""
    nlat, nlon = int(grid["nlat"]), int(grid["nlon"])
    idx = np.asarray(grid["land_flat_index"])
    flat = np.full(nlat * nlon, np.nan, dtype=float)
    flat[idx] = np.asarray(values_npts, dtype=float)
    return flat.reshape(nlat, nlon)


def plot_global(grid: dict[str, Any], values2d: np.ndarray, title: str,
                out_png: str, *, cmap: str = "viridis", label: str = "") -> str:
    """Render a ``(nlat, nlon)`` field on the global grid; write a PNG.

    Matplotlib is imported lazily (cartopy-free fallback: an equal-aspect
    ``pcolormesh`` in plain lon/lat degrees is the PlateCarree look; NaN ocean
    renders light grey). Returns the path written.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat_e = np.asarray(grid["lat_e"])
    lon_e = np.asarray(grid["lon_e"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.92")
    pcm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(values2d),
                        cmap=cm, shading="flat")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(pcm, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label(label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def plot_categorical(grid: dict[str, Any], values2d: np.ndarray, title: str,
                     out_png: str, *, n_cat: int, cmap: str = "tab20",
                     label: str = "") -> str:
    """Render an integer-category ``(nlat, nlon)`` field (e.g. dominant PFT).

    Discrete colour per category 0..``n_cat``-1 with a centred-tick colorbar;
    NaN (no category) renders light grey, like ``plot_global``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    lat_e = np.asarray(grid["lat_e"])
    lon_e = np.asarray(grid["lon_e"])
    cm = plt.get_cmap(cmap, n_cat).copy()
    cm.set_bad("0.92")
    norm = BoundaryNorm(np.arange(-0.5, n_cat + 0.5, 1.0), n_cat)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    pcm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(values2d),
                        cmap=cm, norm=norm, shading="flat")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(pcm, ax=ax, shrink=0.8, pad=0.02, ticks=np.arange(n_cat))
    cb.set_label(label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# --- orchestrator over a landed Run -----------------------------------------


def render_forward_maps(run: Run, execution: str, step: str,
                        out_dir: str | Path, *,
                        biomass_stage: str = "stage_08_cover",
                        establish_stage: str = "stage_06_establish",
                        establish_prev: str = "stage_05_kill_light") -> list[str]:
    """Render the biomass + establishment maps for every successful
    ``(execution, step)`` record from its landed stage + grid npz artifacts.

    Returns the list of PNG paths written (one biomass + one establishment map
    per parameter point). Pure except for those writes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    base = ("ORCHIDEE DGVM-STOMATE chain (JAX) -- forward model on real "
            "WorldClim climate")
    for rec in run.step_records:
        if rec.execution != execution or rec.step != step or rec.error is not None:
            continue
        paths = rec.artifact_paths
        grid = load_artifact(run.run_dir, paths["grid"], "npz")
        tag = "_".join(f"{k}={rec.param_point[k]}"
                       for k in sorted(rec.param_point)) or "default"

        bm = load_artifact(run.run_dir, paths[biomass_stage], "npz")
        written.append(plot_global(
            grid, scatter_to_grid(total_biomass(bm), grid),
            title=f"{base}  |  total live biomass C  [{tag}]",
            out_png=str(out_dir / f"map-biomass-{tag}.png"),
            cmap="viridis", label="total live biomass carbon  [gC m^-2]",
        ))

        est = load_artifact(run.run_dir, paths[establish_stage], "npz")
        prev = load_artifact(run.run_dir, paths[establish_prev], "npz")
        written.append(plot_global(
            grid, scatter_to_grid(establishment_delta(est, prev), grid),
            title=f"{base}  |  establishment signal  [{tag}]",
            out_png=str(out_dir / f"map-establishment-{tag}.png"),
            cmap="magma", label="individuals established this step  [indiv m^-2]",
        ))
    return written


def render_equilibrium_maps(run: Run, execution: str, step: str,
                            out_dir: str | Path, *,
                            equilibrium_stage: str = "stage_08_cover",
                            establish_stage: str = "stage_06_establish",
                            establish_prev: str = "stage_05_kill_light") -> list[str]:
    """Render the equilibrium-state maps the user selected — vegetation cover,
    dominant PFT, individual density, and the (steady) establishment signal —
    for every successful ``(execution, step)`` record.

    Reads the FINAL (equilibrium) day's landed stage + grid npz artifacts of the
    spin-up Execution. Pure except for the PNG writes. Returns the paths written
    (four maps per parameter point). Run this LOCALLY over a run dir copied back
    from the compute host — plotting is not a compute-host concern.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    base = ("ORCHIDEE DGVM-STOMATE chain (JAX) -- equilibrium on real WorldClim "
            "climate")
    for rec in run.step_records:
        if rec.execution != execution or rec.step != step or rec.error is not None:
            continue
        paths = rec.artifact_paths
        grid = load_artifact(run.run_dir, paths["grid"], "npz")
        eq = load_artifact(run.run_dir, paths[equilibrium_stage], "npz")
        tag = "_".join(f"{k}={rec.param_point[k]}"
                       for k in sorted(rec.param_point)) or "default"

        written.append(plot_global(
            grid, scatter_to_grid(vegcover_total(eq), grid),
            title=f"{base}  |  total vegetation cover fraction  [{tag}]",
            out_png=str(out_dir / f"eqmap-vegcover-{tag}.png"),
            cmap="YlGn", label="sum_PFT veget_cov_max  [fraction]",
        ))

        n_pft = int(np.asarray(eq["veget_cov_max"]).shape[1])
        written.append(plot_categorical(
            grid, scatter_to_grid(dominant_pft(eq), grid),
            title=f"{base}  |  dominant PFT (argmax veget_cov_max)  [{tag}]",
            out_png=str(out_dir / f"eqmap-dominant-pft-{tag}.png"),
            n_cat=n_pft, cmap="tab20", label="PFT index",
        ))

        written.append(plot_global(
            grid, scatter_to_grid(total_ind(eq), grid),
            title=f"{base}  |  total individual density  [{tag}]",
            out_png=str(out_dir / f"eqmap-ind-{tag}.png"),
            cmap="viridis", label="sum_PFT ind  [indiv m^-2]",
        ))

        est = load_artifact(run.run_dir, paths[establish_stage], "npz")
        prev = load_artifact(run.run_dir, paths[establish_prev], "npz")
        written.append(plot_global(
            grid, scatter_to_grid(establishment_delta(est, prev), grid),
            title=f"{base}  |  steady establishment signal  [{tag}]",
            out_png=str(out_dir / f"eqmap-establishment-{tag}.png"),
            cmap="magma", label="individuals established this step  [indiv m^-2]",
        ))
    return written


def plot_trajectory(run: Run, execution: str, step: str,
                    out_dir: str | Path) -> list[str]:
    """Plot the spin-up RELAXATION CURVE for every successful record.

    Reads the ``trajectory`` npz (per-model-year global scalars) and draws a
    4-panel figure: total ``ind``, total ``veget_cov_max``, total live biomass
    C, and the year-over-year relative change vs ``conv_tol`` (log-y), with the
    convergence year marked. This is the time-series deliverable for the
    static-climatology spin-up (post-equilibrium years are a flat fixed point,
    so the relaxation itself is what carries temporal information). Local pass.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written: list[str] = []
    for rec in run.step_records:
        if rec.execution != execution or rec.step != step or rec.error is not None:
            continue
        tr = load_artifact(run.run_dir, rec.artifact_paths["trajectory"], "npz")
        yr = np.asarray(tr["model_year"])
        tag = "_".join(f"{k}={rec.param_point[k]}"
                       for k in sorted(rec.param_point)) or "default"
        converged = bool(int(tr["converged"]))
        cyr = int(tr["converged_at_year"])
        tol = float(tr["conv_tol"])

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        panels = [
            ("total_ind", "total individual density  [sum_PFT ind]", False),
            ("total_veget_cov_max", "total vegetation cover  [sum_PFT veget_cov_max]", False),
            ("total_biomass_c", "total live biomass carbon", False),
            ("rel_change", "year-over-year relative change", True),
        ]
        for ax, (key, ylabel, logy) in zip(axes.ravel(), panels):
            y = np.asarray(tr[key], dtype=float)
            ax.plot(yr, y, marker=".", lw=1.2)
            if logy:
                finite = np.isfinite(y) & (y > 0)
                if finite.any():
                    ax.set_yscale("log")
                ax.axhline(tol, color="C3", ls="--", lw=1,
                           label=f"conv_tol = {tol:g}")
                ax.legend(fontsize=8)
            if converged:
                ax.axvline(cyr, color="0.5", ls=":", lw=1)
            ax.set_xlabel("model year")
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.3)

        status = (f"converged at year {cyr}" if converged
                  else f"NOT converged (hit cap at year {int(tr['n_years_run'])})")
        fig.suptitle(
            "ORCHIDEE DGVM-STOMATE chain (JAX) -- spin-up relaxation on real "
            f"WorldClim climate  [{tag}]\n{status}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out_png = str(out_dir / f"spinup-trajectory-{tag}.png")
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
        written.append(out_png)
    return written
