"""Deterministic seeded input-distribution sampler for ORCHIDEE `pftinout`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../pftinout/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original API to the atom callable contract:
`run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE pftinout` @ `src_stomate/lpj_pftinout.f90:128-485`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`
(driver + lifecycle helper `pftinout_clear` @ `:67-69`).

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface.

Sampler-category declaration
----------------------------
    local_stencil_graph_closure + pft_partition_coherent + registry_staged
    (+ cell_iid base for value-channel ports)

- `cell_iid`                    : per-cell iid uniform / Bernoulli draws for
                                  value-channel and LOGICAL ports.
- `local_stencil_graph_closure` : `neighbours` emitted as a deterministic
                                  Fortran-1-based 8-direction 1-D-chain table
                                  (closure-staged topology, not drawn).
- `pft_partition_coherent`      : per-cell `veget_cov_max` slices repaired
                                  so the sum over PFTs 2..nvm stays within
                                  the unit-cell budget (<= 1.0).
- `registry_staged`             : the 13-PFT roster (`natural`, `is_tree`)
                                  is a staged registry table, not sampled.

Data protocol
-------------
The sampler emits pure numpy ndarrays. Each port value carries `data` / `dims`
/ `units` metadata in a `PortValue`. The `Inputs` frozen dataclass keys ports
by name. Wire-format encoding (ASCII-only-stdin) is the separate distributor's
job (`distributor_ascii_stdin.py`); the sampler is wire-format-agnostic.

Mode binding
------------
The pftinout body branches only on `treat_expansion` (numerically); the
`firstcall` lifecycle flag gates only a diagnostic write (no numerical effect)
and is pinned to 0 here. Hence only 2 modes:

    mode_index | probe_id  | treat_expansion | firstcall
    -----------|-----------|-----------------|----------
        0      | pftinout.t0 |       0       |     0
        1      | pftinout.t1 |       1       |     0

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# nvm = 13 ties the sampler to the standard 13-PFT pft.def deployment the
# round-002 probe's lowered PFT tables witness.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — standard 13-PFT pft.def deployment
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements (carbon only) — constantes_var.f90:185
_NLEAFAGES = 4     # leaf-age classes — constantes_var.f90:150
_NBNEIGHB = 8      # neighbour-table arity — source aborts for /= 8 (:320-323)

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the original sweep ran across these three values).
_NPTS_SWEEP = (1, 8, 64)

# Vegetation-dynamics time step (days). The original sampler uses 30.0 d
# (stomate_period_days canonical); dt only enters the body as `dt/one_year`
# (RIP_time advance, ind_0 scaling). Held fixed at 30.0 d.
_DT_DAYS = 30.0

# Mode-flag rotation — the pftinout body branches only on `treat_expansion`.
# `firstcall` is pinned to 0 (the lifecycle flag carries no numerical signal
# — jax_op.py `firstcall_i` is consumed only as a trace token; the Fortran
# probe sets `firstcall_pftinout = .FALSE.` and the only WRITE it gates is
# routed to a scratch unit).
_MODES = (
    ("pftinout.t0", 0, 0),   # treat_expansion = .FALSE.
    ("pftinout.t1", 1, 0),   # treat_expansion = .TRUE.
)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `pftinout`.

    `npts`     — horizontal land-domain cell count (free axis at the Execution
                 layer).
    `NbNeighb` — neighbour-table arity. Held fixed at 8: the source aborts via
                 `ipslerr` if `NbNeighb /= 8` (`lpj_pftinout.f90:320-323`).
    """

    npts: int
    NbNeighb: int = _NBNEIGHB
    nvm: int = _NVM
    nparts: int = _NPARTS
    nelements: int = _NELEMENTS
    nleafages: int = _NLEAFAGES


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `pftinout` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of
    the on-wire payload-port tensor surface.
    """

    # scalar header port
    dt: PortValue
    # INTENT(in) payload ports (probe READ order)
    adapted: PortValue
    regenerate: PortValue
    cn_ind: PortValue
    neighbours: PortValue
    # INTENT(inout) payload ports (probe READ order)
    veget_cov_max: PortValue
    biomass: PortValue
    ind: PortValue
    age: PortValue
    leaf_frac: PortValue
    npp_longterm: PortValue
    lm_lastyearmax: PortValue
    senescence: PortValue
    PFTpresent: PortValue
    everywhere: PortValue
    when_growthinit: PortValue
    need_adjacent: PortValue
    RIP_time: PortValue
    co2_to_bm: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    treat_expansion: int
    firstcall: int
    _extent: SpatialExtent

    # Probe READ order for the ASCII Variant-3 distributor.
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "adapted", "regenerate", "cn_ind", "neighbours", "veget_cov_max",
        "biomass", "ind", "age", "leaf_frac", "npp_longterm",
        "lm_lastyearmax", "senescence", "PFTpresent", "everywhere",
        "when_growthinit", "need_adjacent", "RIP_time", "co2_to_bm",
    )


def _build_neighbours(npts: int) -> np.ndarray:
    """Deterministic Fortran-1-based 8-direction 1-D-chain neighbour table.

    `local_stencil_graph_closure` topology: slot 1 (North) carries the
    previous cell (1-based), slot 3 (East) carries the next cell (1-based),
    all other slots stay 0 (the Fortran no-neighbour marker — the body's
    `neighbours(i,k) > 0` guard skips them). The topology is staged, not
    drawn.

    Returns int32 `(npts, NbNeighb)`, Fortran 1-based indices.
    """
    nb = np.zeros((npts, _NBNEIGHB), dtype=np.int32)
    for i in range(npts):
        cell_1based = i + 1
        if cell_1based > 1:
            nb[i, 0] = cell_1based - 1   # slot 1 (North): previous cell
        if cell_1based < npts:
            nb[i, 2] = cell_1based + 1   # slot 3 (East): next cell
        # slots 5,7 (S,W) and 2,4,6,8 (diagonals) stay 0 in a 1-D chain
    return nb


def _repair_veget_cov_max(veg: np.ndarray) -> np.ndarray:
    """Deterministic repair: pft_partition_coherent natural-cover budget.

    The source body's `fracnat` arithmetic (`lpj_pftinout.f90:213-217`,
    `fracnat = 1 - sum_{agri j} veget_cov_max(:,j)`) assumes the agricultural
    coverage does not over-fill the cell, and the natural-PFT coverage is the
    natural part of a partition of the unit cell. A per-PFT iid draw can sum
    above 1. We repair per cell so that the sum over ALL PFT slots 2..nvm of
    veget_cov_max stays <= 1 (slot 1 / index 0 is bare soil, kept at 0 — the
    source loops `j=2,nvm`).
    """
    out = veg.copy()
    out[:, 0] = 0.0                                   # PFT 1 = bare soil
    budget = 1.0
    s = out[:, 1:].sum(axis=1)                        # per-cell sum over PFTs 2..nvm
    over = s > budget
    if np.any(over):
        scale = np.where(over, budget / np.maximum(s, 1e-300), 1.0)
        out[:, 1:] = out[:, 1:] * scale[:, None]
    return out


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `pftinout` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 2).
    """
    npts = ext.npts
    nvm = ext.nvm
    nparts = ext.nparts
    nelements = ext.nelements
    nleafages = ext.nleafages
    probe_id, treat_expansion, firstcall = _MODES[draw_index % len(_MODES)]

    sh2 = (npts, nvm)

    # ---- INTENT(in) value-channel ports (random_iid) -----------------------

    # adapted / regenerate: winter-not-too-cold / winter-sufficient indicators,
    # unitless in [0,1]. Drawn U[0,1] so draws straddle adapted_crit ~ 0.632
    # and regenerate_crit ~ 0.368.
    adapted = rng.uniform(0.0, 1.0, size=sh2)
    regenerate = rng.uniform(0.0, 1.0, size=sh2)
    # cn_ind: crown area of an individual, m^2. U[0.05, 5.0].
    cn_ind = rng.uniform(0.05, 5.0, size=sh2)
    # neighbours: random_structured / local_stencil_graph_closure.
    neighbours = _build_neighbours(npts)

    # ---- INTENT(inout) ports (initial state the operator reads) -----------

    # veget_cov_max: maximal coverage fraction, unitless in [0,1]. Drawn
    # U[0,0.3] per PFT then repaired so the per-cell partition stays within
    # the unit-cell budget (pft_partition_coherent).
    veget_raw = rng.uniform(0.0, 0.3, size=sh2)
    veget_cov_max = _repair_veget_cov_max(veget_raw)

    # biomass: gC m^-2, non-negative. U[0,100] per (cell,PFT,part,element).
    biomass = rng.uniform(0.0, 100.0, size=(npts, nvm, nparts, nelements))
    # ind: density of individuals, m^-2, non-negative. U[0,1].
    ind = rng.uniform(0.0, 1.0, size=sh2)
    # age: mean age, years, non-negative. U[0,100].
    age = rng.uniform(0.0, 100.0, size=sh2)
    # leaf_frac: per-(cell,PFT) simplex sum-to-1 (random_structured).
    lf_raw = rng.uniform(0.0, 1.0, size=(npts, nvm, nleafages))
    leaf_frac = lf_raw / lf_raw.sum(axis=-1, keepdims=True)
    # npp_longterm: gC m^-2 year^-1, non-negative. U[0,20].
    npp_longterm = rng.uniform(0.0, 20.0, size=sh2)
    # lm_lastyearmax: last year's max leaf mass, gC m^-2, non-negative. U[0,5].
    lm_lastyearmax = rng.uniform(0.0, 5.0, size=sh2)
    # senescence: LOGICAL Bernoulli(0.5).
    senescence = rng.integers(0, 2, size=sh2, dtype=np.int32).astype(bool)
    # PFTpresent: LOGICAL Bernoulli(0.5) — gates introduce vs elimination vs
    # prescribe branches.
    PFTpresent = rng.integers(0, 2, size=sh2, dtype=np.int32).astype(bool)
    # everywhere: ubiquity in the grid box, unitless in [0,1]. U[0,1].
    everywhere = rng.uniform(0.0, 1.0, size=sh2)
    # when_growthinit: days since growing-season start, days. U[0,200].
    when_growthinit = rng.uniform(0.0, 200.0, size=sh2)
    # need_adjacent: LOGICAL Bernoulli(0.5) — gates the neighbour-seed branch.
    need_adjacent = rng.integers(0, 2, size=sh2, dtype=np.int32).astype(bool)
    # RIP_time: time since last elimination, years. U[0,3] — straddles
    # RIP_time_min = 1.25 so both reintroduction branches fire.
    RIP_time = rng.uniform(0.0, 3.0, size=sh2)
    # co2_to_bm: biomass uptaken, gC m^-2 day^-1, non-negative. U[0,10].
    co2_to_bm = rng.uniform(0.0, 10.0, size=sh2)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(_DT_DAYS, dtype=np.float64), (), "d"),
        adapted=pv(adapted, ("npts", "nvm"), None),
        regenerate=pv(regenerate, ("npts", "nvm"), None),
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        neighbours=pv(neighbours, ("npts", "NbNeighb"), None),
        veget_cov_max=pv(veget_cov_max, ("npts", "nvm"), None),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        age=pv(age, ("npts", "nvm"), "yr"),
        leaf_frac=pv(leaf_frac, ("npts", "nvm", "nleafages"), None),
        npp_longterm=pv(npp_longterm, ("npts", "nvm"), "gC m-2 yr-1"),
        lm_lastyearmax=pv(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        senescence=pv(senescence, ("npts", "nvm"), None),
        PFTpresent=pv(PFTpresent, ("npts", "nvm"), None),
        everywhere=pv(everywhere, ("npts", "nvm"), None),
        when_growthinit=pv(when_growthinit, ("npts", "nvm"), "d"),
        need_adjacent=pv(need_adjacent, ("npts", "nvm"), None),
        RIP_time=pv(RIP_time, ("npts", "nvm"), "yr"),
        co2_to_bm=pv(co2_to_bm, ("npts", "nvm"), "gC m-2 d-1"),
        probe_id=probe_id,
        treat_expansion=treat_expansion,
        firstcall=firstcall,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the 2 `_MODES` rows binds the trio
    `(treat_expansion, firstcall)`. The same `(seed, npts, mode_index)` triple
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
    out["dt"] = inp.dt.data
    # mode-flag header
    out["treat_expansion"] = np.int32(inp.treat_expansion)
    out["firstcall"] = np.int32(inp.firstcall)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["NbNeighb"] = np.int32(inp._extent.NbNeighb)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
