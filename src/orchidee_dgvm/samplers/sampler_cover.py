"""Deterministic seeded input-distribution sampler for ORCHIDEE `cover`.

Operator-target
---------------
`SUBROUTINE cover` @ extracted from `probe_chain.F90:1372-1561` (which
reproduces `src_stomate/lpj_cover.f90` verbatim at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`). Cover is the carbon-conservation
dilution-rescale step in the DGVM chain — given a vegetation-cover delta, it
rebalances biomass / litter / soil-carbon / respiration pools so total stock
is conserved across coverage changes.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent + registry_staged.

- `cell_iid`              : per-cell iid draws for value-channel ports.
- `pft_partition_coherent`: per-cell `veget_cov_max_old` and (in mode 0)
                            `veget_cov_max` rows are PFT-coverage partitions
                            (sum <= 1).
- `registry_staged`       : the `natural` PFT table and the `ok_dgvm` mode
                            flag ride the wire as closure metadata.

Mode binding
------------
Cover has one body-gating flag `ok_dgvm` (the entire SUBROUTINE body is wrapped
in `IF (ok_dgvm) THEN ... END IF`, probe_chain.F90:1426). To exercise both the
active and the no-op branches we rotate the same flag through three arms with
distinct draw-side stresses on `veget_cov_max - veget_cov_max_old` so the
donor / recipient PFT partitions are non-trivial:

| `mode_index` | arm_name              | `ok_dgvm` | delta-stress           |
|:-:|:----------------------|:---------:|:-----------------------|
| 0 | arm_dgvm_balanced     | 1 | new = ind*cn_ind (default cover invariant; minimal delta) |
| 1 | arm_dgvm_donor_heavy  | 1 | new = old then 4 PFTs scaled down by 0.5 (donor cluster) |
| 2 | arm_dgvm_recip_heavy  | 1 | new = old then 4 PFTs scaled up by 1.5 (recipient cluster) |
| 3 | arm_static_no_op      | 0 | body is gated off; ports return unchanged |

The donor-/recipient-heavy arms produce non-zero `delta_veg_sum` so the L1485
donor and L1503 recipient branches of cover both fire. Arm 0 stresses the
default DGVM steady-state — `veget_cov_max(:,j) = ind(:,j)*cn_ind(:,j)` is the
update rule cover applies at L1433, so when the draw seeds the same value the
delta is near zero and the dilution-rescale is degenerate.

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (probe_chain.F90:52-58, the
# round-005 chain probe deployment). Cover does not vary nvm — it is hardcoded
# at the deployment value.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count
_NPARTS = 8        # biomass-pool partition
_NELEMENTS = 1     # element count (icarbon only)
_NLITT = 2         # litter-pool partition (metabolic/structural)
_NLEVS = 2         # litter-level (above/below)
_NCARB = 3         # soil-carbon pool count (active/slow/passive)

# 0-indexed bare-soil slot (Fortran ibare_sechiba=1)
_IBARE = 0

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer).
_NPTS_SWEEP = (1, 4, 16)

# Mode-flag + delta-stress rotation. (arm_name, ok_dgvm, delta_stress_key).
_MODES = (
    ("arm_dgvm_balanced",    1, "balanced"),
    ("arm_dgvm_donor_heavy", 1, "donor"),
    ("arm_dgvm_recip_heavy", 1, "recipient"),
    ("arm_static_no_op",     0, "balanced"),
)

# Canonical ORCHIDEE 13-PFT `natural` roster — matches probe_chain.F90:160-162.
# PFT 0 (bare soil) is .TRUE.; PFTs 12-13 (agri C3/C4) are .FALSE.; the rest
# are .TRUE. (natural).
_PFT_NATURAL = np.array(
    [True, True, True, True, True, True, True,
     True, True, True, True, False, False],
    dtype=np.bool_,
)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `cover`.

    `npts` is the horizontal land-domain cell count (free axis at the Execution
    layer). The physical-semantic counts are fixed module constants and carried
    here only for distributor convenience.
    """

    npts: int
    nvm: int = _NVM
    nparts: int = _NPARTS
    nelements: int = _NELEMENTS
    nlitt: int = _NLITT
    nlevs: int = _NLEVS
    ncarb: int = _NCARB


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `cover` port surface — one draw.

    Field order matches the source-of-record arglist
    (probe_chain.F90:1372-1394). The `closure` dict carries the `natural` PFT
    table and the `ok_dgvm` mode flag (registry-staged).
    """

    # INTENT(in) ports (probe READ order)
    cn_ind: PortValue
    ind: PortValue
    veget_cov_max_old: PortValue
    # INTENT(inout) ports (probe READ order)
    lai: PortValue
    litter: PortValue
    carbon: PortValue
    biomass: PortValue
    veget_cov_max: PortValue
    turnover_daily: PortValue
    bm_to_litter: PortValue
    co2_to_bm: PortValue
    co2_fire: PortValue
    resp_hetero: PortValue
    resp_hetero_litter: PortValue
    resp_hetero_soil: PortValue
    resp_maint: PortValue
    resp_growth: PortValue
    gpp_daily: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    arm_name: str
    ok_dgvm: int
    _extent: SpatialExtent
    # registry-staged closure tables (Variant-3 wire closure section)
    closure: dict[str, Any] = field(default_factory=dict)

    # Probe READ order for the ascii-stdin distributor (payload section).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "cn_ind", "ind", "veget_cov_max_old", "lai",
        "litter", "carbon", "biomass", "veget_cov_max",
        "turnover_daily", "bm_to_litter",
        "co2_to_bm", "co2_fire",
        "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
        "resp_maint", "resp_growth", "gpp_daily",
    )


# ---------------------------------------------------------------------------
# Per-port draw helpers.
# ---------------------------------------------------------------------------
def _draw_veget_partition(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`veget_cov_max(npts, nvm)` — per-cell PFT-coverage partition.

    Each row sums to <= 1; PFT-0 (bare soil) carries the residual. Roughly
    half the cells get a non-trivial vegetation cover; the rest stay near
    bare-only.
    """
    veget = np.zeros((npts, _NVM), dtype=np.float64)
    bare_only = rng.random(npts) < 0.15
    for i in range(npts):
        if bare_only[i]:
            veget[i, 0] = 1.0
            continue
        bare = rng.uniform(0.05, 0.40)
        alpha = rng.uniform(0.5, 2.0, size=_NVM - 1)
        frac = rng.dirichlet(alpha) * (1.0 - bare)
        # Restrict to a regional subset; rescale to preserve partition sum.
        keep = rng.random(_NVM - 1) < 0.6
        if keep.any():
            frac = np.where(keep, frac, 0.0)
            s = frac.sum()
            if s > 0.0:
                frac = frac * (1.0 - bare) / s
        else:
            frac = np.zeros(_NVM - 1, dtype=np.float64)
        veget[i, 0] = bare
        veget[i, 1:] = frac
    return veget


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `cover` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    arm_name, ok_dgvm, delta_stress = _MODES[draw_index % len(_MODES)]

    # --- INTENT(in) ports ----------------------------------------------------
    # cn_ind: crown area per individual [m^2]; envelope [0, 10] (physically
    # bounded by the maximum tree-crown footprint in ORCHIDEE).
    cn_ind = rng.uniform(0.0, 10.0, size=(npts, _NVM)).astype(np.float64)
    # ind: density of individuals [1/m^2]; envelope [0, 0.5] (physically
    # bounded by maximum stand density).
    ind = rng.uniform(0.0, 0.5, size=(npts, _NVM)).astype(np.float64)
    # veget_cov_max_old: previous-step coverage partition.
    vmax_old = _draw_veget_partition(rng, npts)

    # --- veget_cov_max (recomputed inside cover) ----------------------------
    # The body sets veget_cov_max(:,j) := ind(:,j)*cn_ind(:,j) for natural PFTs
    # at L1433. The INPUT veget_cov_max read at the chain entry only matters
    # for the non-natural PFTs (frac_nat subtraction at L1436); the natural
    # slots are overwritten. We seed veget_cov_max from vmax_old with a small
    # delta perturbation to exercise the donor / recipient branches.
    if delta_stress == "balanced":
        vmax = vmax_old.copy()
    else:
        vmax = vmax_old.copy()
        # Pick four natural PFTs to perturb; the rest stay equal.
        perturb_pfts = np.array([1, 3, 5, 7])
        scale = 0.5 if delta_stress == "donor" else 1.5
        vmax[:, perturb_pfts] = vmax_old[:, perturb_pfts] * scale
        # Re-balance the bare slot so each row stays within [0, 1+eps].
        vmax[:, 0] = np.maximum(0.0, 1.0 - vmax[:, 1:].sum(axis=1))

    # --- INTENT(inout) ports -------------------------------------------------
    # lai: leaf-area index; body never reads/writes it (carried for arglist
    # symmetry). [0, 8] envelope.
    lai = rng.uniform(0.0, 8.0, size=(npts, _NVM)).astype(np.float64)
    # litter(npts, nlitt, nvm, nlevs, nelements) — non-negative C pools.
    litter = rng.uniform(
        0.0, 100.0, size=(npts, _NLITT, _NVM, _NLEVS, _NELEMENTS)
    ).astype(np.float64)
    # carbon(npts, ncarb, nvm) — soil-carbon pools.
    carbon = rng.uniform(0.0, 500.0, size=(npts, _NCARB, _NVM)).astype(np.float64)
    # biomass(npts, nvm, nparts, nelements) — non-negative C pools.
    biomass = rng.uniform(
        0.0, 20.0, size=(npts, _NVM, _NPARTS, _NELEMENTS)
    ).astype(np.float64)
    # turnover_daily / bm_to_litter — same shape as biomass.
    turnover_daily = rng.uniform(
        0.0, 0.5, size=(npts, _NVM, _NPARTS, _NELEMENTS)
    ).astype(np.float64)
    bm_to_litter = rng.uniform(
        0.0, 0.5, size=(npts, _NVM, _NPARTS, _NELEMENTS)
    ).astype(np.float64)
    # CO2 fluxes / respiration: small positive scalars per (cell, PFT).
    co2_to_bm = rng.uniform(0.0, 5.0, size=(npts, _NVM)).astype(np.float64)
    co2_fire = rng.uniform(0.0, 2.0, size=(npts, _NVM)).astype(np.float64)
    resp_hetero = rng.uniform(0.0, 3.0, size=(npts, _NVM)).astype(np.float64)
    resp_hetero_litter = rng.uniform(0.0, 1.5, size=(npts, _NVM)).astype(np.float64)
    resp_hetero_soil = rng.uniform(0.0, 1.5, size=(npts, _NVM)).astype(np.float64)
    resp_maint = rng.uniform(0.0, 4.0, size=(npts, _NVM)).astype(np.float64)
    resp_growth = rng.uniform(0.0, 2.0, size=(npts, _NVM)).astype(np.float64)
    gpp_daily = rng.uniform(0.0, 8.0, size=(npts, _NVM)).astype(np.float64)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        veget_cov_max_old=pv(vmax_old, ("npts", "nvm"), "1"),
        lai=pv(lai, ("npts", "nvm"), "1"),
        litter=pv(litter, ("npts", "nlitt", "nvm", "nlevs", "nelements"), "gC m-2"),
        carbon=pv(carbon, ("npts", "ncarb", "nvm"), "gC m-2"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        veget_cov_max=pv(vmax, ("npts", "nvm"), "1"),
        turnover_daily=pv(turnover_daily, ("npts", "nvm", "nparts", "nelements"), "gC m-2 d-1"),
        bm_to_litter=pv(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2 d-1"),
        co2_to_bm=pv(co2_to_bm, ("npts", "nvm"), "gC m-2 d-1"),
        co2_fire=pv(co2_fire, ("npts", "nvm"), "gC m-2 d-1"),
        resp_hetero=pv(resp_hetero, ("npts", "nvm"), "gC m-2 d-1"),
        resp_hetero_litter=pv(resp_hetero_litter, ("npts", "nvm"), "gC m-2 d-1"),
        resp_hetero_soil=pv(resp_hetero_soil, ("npts", "nvm"), "gC m-2 d-1"),
        resp_maint=pv(resp_maint, ("npts", "nvm"), "gC m-2 d-1"),
        resp_growth=pv(resp_growth, ("npts", "nvm"), "gC m-2 d-1"),
        gpp_daily=pv(gpp_daily, ("npts", "nvm"), "gC m-2 d-1"),
        arm_name=arm_name,
        ok_dgvm=ok_dgvm,
        _extent=ext,
        closure={
            "ok_dgvm": bool(ok_dgvm),
            "pft_natural": _PFT_NATURAL,
        },
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    The same `(seed, npts, mode_index)` triple always yields the same
    `Inputs` (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + mode scalars.

    Lands cleanly as an `npz` artifact (the framework's `npz` serializer
    accepts a dict-of-ndarrays). Scalars are kept as 0-d arrays for npz
    packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    # mode-flag header
    out["ok_dgvm"] = np.int32(inp.ok_dgvm)
    out["arm_name"] = np.array(inp.arm_name, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    # registry-staged PFT closure
    out["pft_natural"] = inp.closure["pft_natural"]
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with
    `outputs = {"draw": {"format": "npz"}}`. Sibling atoms (`jax_op`,
    `oracle`) call `draw_inputs(...)` directly rather than going through this
    dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
