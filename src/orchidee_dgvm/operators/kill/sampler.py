"""Deterministic seeded input-distribution sampler for ORCHIDEE `kill`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../kill/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `_draw_one(rng, ext, draw_index)` API
to the atom callable contract: `run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE kill` @ `src_stomate/lpj_kill.f90:63-262`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent (structured kill-trigger seeding)

- `cell_iid`                  : per-(cell, PFT, ...) iid uniform draws for
                                value-channel ports.
- `pft_partition_coherent`    : kill-predicate triggers seeded per natural PFT
                                slot (j>=1; bare ground j=0 skipped by the
                                source `DO j=2,nvm`) so both kill branches
                                fire non-trivially.

Mode binding
------------
Two swept boolean flags `(ok_dgvm, lpj_gap_const_mort)` rotated through the
four `_MODES` rows (the closed-G witness pattern, transcribed from
contract-stress-test round-001 sampler `_MODE_ROTATION`).

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# nvm = 13 ties the sampler to the standard 13-PFT pft.def deployment the
# round-002 probe's lowered PFT tables witness.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — pft_parameters_var.f90:37
_NLEAFAGES = 4     # leaf-age classes — constantes_var.f90:150
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements (carbon only) — constantes_var.f90:185

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the original sweep ran across these three values).
_NPTS_SWEEP = (1, 8, 32)

# Mode-flag rotation — the closed-G `_MODES` witness pattern.
# Each row pins (probe_id, ok_dgvm, lpj_gap_const_mort).
_MODES: tuple[tuple[str, int, int], ...] = (
    ("kill.p01", 1, 0),  # ok_dgvm_T__gap_F
    ("kill.p02", 1, 1),  # ok_dgvm_T__gap_T
    ("kill.p03", 0, 0),  # ok_dgvm_F__gap_F
    ("kill.p04", 0, 1),  # ok_dgvm_F__gap_T
)

# Per-port admissible-input bounds (source-derived; see provenance table in the
# original sampler's docstring).
_BOUNDS_REAL: dict[str, tuple[float, float]] = {
    "lm_lastyearmax": (0.0, 1.0e4),
    "ind": (0.0, 1.0e3),
    "cn_ind": (0.0, 1.0e2),
    "RIP_time": (0.0, 1.0e3),
    "age": (0.0, 1.0e3),
    "when_growthinit": (0.0, 1.0e6),
    "everywhere": (0.0, 1.0),
    "veget_cov_max": (0.0, 1.0),
    "npp_longterm": (-1.0e3, 1.0e4),
    "leaf_age": (0.0, 1.0e3),
    "leaf_frac": (0.0, 1.0),
    "biomass": (0.0, 1.0e4),
    "bm_to_litter": (0.0, 1.0e3),
}

_PROB_PFTPRESENT: float = 0.85
_PROB_SENESCENCE: float = 0.5

# Kill-path coverage: per draw, this fraction of cells per natural-PFT slot is
# nudged into kill-eligible state so both source kill branches are exercised
# non-trivially. The remaining cells stay in the broad no-kill distribution.
_KILL_FRACTION_PER_PFT: float = 0.30

# Source PARAMETER lifted as a constant: the kill-predicate threshold.
# constantes_var.f90:130.
_MIN_STOMATE: float = 1.0e-8


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime + physical-semantic extents for `kill`.

    `npts` is the horizontal land-domain cell count (free axis at the Execution
    layer). nvm / nleafages / nparts / nelements are physical-semantic counts
    pinned to the round-002 probe's deployment.
    """

    npts: int
    nvm: int = _NVM
    nleafages: int = _NLEAFAGES
    nparts: int = _NPARTS
    nelements: int = _NELEMENTS


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `kill` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of the
    on-wire payload-port tensor surface. `lai` (body-inactive INTENT(in)) and
    `whichroutine` (diagnostic-only INTENT(in)) are NOT fields.
    """

    # INTENT(in) payload port (1)
    lm_lastyearmax: PortValue
    # INTENT(inout) payload ports (14, probe READ order)
    ind: PortValue
    PFTpresent: PortValue
    cn_ind: PortValue
    senescence: PortValue
    RIP_time: PortValue
    age: PortValue
    when_growthinit: PortValue
    everywhere: PortValue
    veget_cov_max: PortValue
    npp_longterm: PortValue
    leaf_age: PortValue
    leaf_frac: PortValue
    biomass: PortValue
    bm_to_litter: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    ok_dgvm: int
    lpj_gap_const_mort: int
    _extent: SpatialExtent

    # Probe READ order for the round-002 ascii-stdin distributor.
    # Transcribed from probe_kill.F90 read order (probe_kill.F90:599-613).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "lm_lastyearmax",
        "ind",
        "PFTpresent",
        "cn_ind",
        "senescence",
        "RIP_time",
        "age",
        "when_growthinit",
        "everywhere",
        "veget_cov_max",
        "npp_longterm",
        "leaf_age",
        "leaf_frac",
        "biomass",
        "bm_to_litter",
    )


def _draw_real(
    rng: np.random.Generator, name: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Per-element iid uniform draw over the source-derived envelope."""
    lo, hi = _BOUNDS_REAL[name]
    return rng.uniform(lo, hi, size=shape).astype(np.float64)


def _seed_dgvm_kill_triggers(
    rng: np.random.Generator,
    ind: np.ndarray,
    lm_lastyearmax: np.ndarray,
    PFTpresent: np.ndarray,
) -> None:
    """Structure the DGVM kill branch (`lpj_kill.f90:131-137`).

    The DGVM WHERE fires when `PFTpresent .AND. (ind < min_stomate .OR.
    lm_lastyearmax < min_stomate)`.
    """
    npts, nvm = ind.shape
    n_kill = max(1, int(round(_KILL_FRACTION_PER_PFT * npts)))
    for j in range(1, nvm):  # 0-based; source loop is DO j=2,nvm
        cells = rng.choice(npts, size=min(n_kill, npts), replace=False)
        PFTpresent[cells, j] = True
        half = len(cells) // 2 if len(cells) >= 2 else len(cells)
        ind[cells[:half], j] = 0.0
        if len(cells) > half:
            lm_lastyearmax[cells[half:], j] = 0.0


def _seed_static_kill_triggers(
    rng: np.random.Generator,
    ind: np.ndarray,
    biomass: np.ndarray,
    PFTpresent: np.ndarray,
) -> None:
    """Structure the STOMATE-no-DGVM kill branch (`lpj_kill.f90:144-151`).

    0-based compartment indices: ICARBRES=7, IROOT=5, ILEAF=0; ICARBON=0
    (Fortran 1-based icarbres=8, iroot=6, ileaf=1, icarbon=1).
    """
    ICARBRES, IROOT, ILEAF, ICARBON = 7, 5, 0, 0
    npts, nvm = ind.shape
    n_kill = max(1, int(round(_KILL_FRACTION_PER_PFT * npts)))
    neg = -10.0 * _MIN_STOMATE
    for j in range(1, nvm):  # 0-based; source loop is DO j=2,nvm
        cells = rng.choice(npts, size=min(n_kill, npts), replace=False)
        PFTpresent[cells, j] = True
        # predicate requires ind strictly positive
        ind[cells, j] = np.maximum(ind[cells, j], 1.0)
        third = max(1, len(cells) // 3)
        # group 1: icarbres <= zero (driven to exactly zero)
        biomass[cells[:third], j, ICARBRES, ICARBON] = 0.0
        # group 2: iroot < -min_stomate
        if len(cells) > third:
            biomass[cells[third:2 * third], j, IROOT, ICARBON] = neg
        # group 3: ileaf < -min_stomate
        if len(cells) > 2 * third:
            biomass[cells[2 * third:], j, ILEAF, ICARBON] = neg


def _draw_one(
    rng: np.random.Generator, ext: SpatialExtent, draw_index: int
) -> Inputs:
    """One deterministic draw — a populated `kill` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    nvm = ext.nvm
    nleafages = ext.nleafages
    nparts = ext.nparts
    nelements = ext.nelements

    probe_id, ok_dgvm, lpj_gap_const_mort = _MODES[draw_index % len(_MODES)]

    s2 = (npts, nvm)
    s3 = (npts, nvm, nleafages)
    s4 = (npts, nvm, nparts, nelements)

    # 13 REAL value-channel ports — cell_iid uniform draws
    lm_lastyearmax = _draw_real(rng, "lm_lastyearmax", s2)
    ind = _draw_real(rng, "ind", s2)
    cn_ind = _draw_real(rng, "cn_ind", s2)
    RIP_time = _draw_real(rng, "RIP_time", s2)
    age = _draw_real(rng, "age", s2)
    when_growthinit = _draw_real(rng, "when_growthinit", s2)
    everywhere = _draw_real(rng, "everywhere", s2)
    veget_cov_max = _draw_real(rng, "veget_cov_max", s2)
    npp_longterm = _draw_real(rng, "npp_longterm", s2)
    leaf_age = _draw_real(rng, "leaf_age", s3)
    leaf_frac = _draw_real(rng, "leaf_frac", s3)
    biomass = _draw_real(rng, "biomass", s4)
    bm_to_litter = _draw_real(rng, "bm_to_litter", s4)

    # 2 LOGICAL ports — Bernoulli draws
    PFTpresent = rng.random(s2) < _PROB_PFTPRESENT
    senescence = rng.random(s2) < _PROB_SENESCENCE

    # kill-path coverage seeding for the active branch.
    # The two kill branches are mutually exclusive at the WHERE-mask level
    # (selected by the `ok_dgvm` scalar).
    if ok_dgvm:
        _seed_dgvm_kill_triggers(rng, ind, lm_lastyearmax, PFTpresent)
    else:
        _seed_static_kill_triggers(rng, ind, biomass, PFTpresent)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        lm_lastyearmax=pv(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        PFTpresent=pv(PFTpresent, ("npts", "nvm"), None),
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        senescence=pv(senescence, ("npts", "nvm"), None),
        RIP_time=pv(RIP_time, ("npts", "nvm"), "yr"),
        age=pv(age, ("npts", "nvm"), "yr"),
        when_growthinit=pv(when_growthinit, ("npts", "nvm"), "d"),
        everywhere=pv(everywhere, ("npts", "nvm"), None),
        veget_cov_max=pv(veget_cov_max, ("npts", "nvm"), None),
        npp_longterm=pv(npp_longterm, ("npts", "nvm"), "gC m-2 yr-1"),
        leaf_age=pv(leaf_age, ("npts", "nvm", "nleafages"), "d"),
        leaf_frac=pv(leaf_frac, ("npts", "nvm", "nleafages"), None),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        bm_to_litter=pv(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2 d-1"),
        probe_id=probe_id,
        ok_dgvm=ok_dgvm,
        lpj_gap_const_mort=lpj_gap_const_mort,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the four `_MODES` rows binds the pair
    `(ok_dgvm, lpj_gap_const_mort)`. The same `(seed, npts, mode_index)` triple
    always yields the same `Inputs` (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + mode scalars.

    Lands cleanly as an `npz` artifact (the framework's `npz` serializer accepts
    a dict-of-ndarrays). Scalars are kept as 0-d arrays for npz packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    # mode-flag header
    out["ok_dgvm"] = np.int32(inp.ok_dgvm)
    out["lpj_gap_const_mort"] = np.int32(inp.lpj_gap_const_mort)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    out["nleafages"] = np.int32(inp._extent.nleafages)
    out["nparts"] = np.int32(inp._extent.nparts)
    out["nelements"] = np.int32(inp._extent.nelements)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
