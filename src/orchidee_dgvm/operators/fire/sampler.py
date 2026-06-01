"""Deterministic seeded input-distribution sampler for ORCHIDEE `fire`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../fire/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `_draw_one(rng, ext, idx)` API to the
atom callable contract: `run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE fire` @ `src_stomate/lpj_fire.f90:120-519`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface
(12 payload ports — `veget_cov_max` is dropped as body-inactive per the
round-002 probe's wire).

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent

- `cell_iid`                : per-cell admissible-bound iid draws (fire is a
                              per-cell tendency operator with no cross-cell
                              coupling).
- `pft_partition_coherent`  : trivially satisfied — fire has no within-cell
                              PFT budget constraint (tendency operator, not
                              partition-tracked).

Data protocol
-------------
The sampler emits pure numpy ndarrays. The `Inputs` frozen dataclass keys
ports by name. Wire-format encoding (ASCII header + binary big payload via
the `argv_binary_ascii_header` distributor) is the separate distributor's
job (`distributor_argv_binary.py`); the sampler is wire-format-agnostic.

Mode binding
------------
Four mode arms p01..p04 rotate the trio
`(disable_fire, spinup_analytic, ok_dgvm, lpj_gap_const_mort)`:

    p01: ok_dgvm ON                      — fire ENABLED, dgvm dynamic
    p02: disable_fire ON                 — the source default per
                                           constantes_var.f90:341
    p03: spinup_analytic ON              — MatrixA analytic-spinup branch
                                           (lpj_fire.f90:476-490)
    p04: ok_dgvm OFF + gap_const_mort ON — no dynamic tree-density gate

`mode_index ∈ {0..3}` selects the row directly.

Op-specific axes
----------------
In addition to `nvm=13` (pinned), `fire` carries the physical-semantic axes
`nlitt=2` (litter pools — metabolic, structural) and `nlevs=2` (litter
levels — above, below). `nparts=8`, `nelements=1`, `nbpools=7` (MatrixA).

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the
sampler with the same `(seed, npts, mode_index)` reproduces byte-identical
ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# nvm is pinned by the round-002 probe's `ERROR STOP 3`; the rest are
# preserved-as-source compile-time PARAMETERs the probe carries.
# ---------------------------------------------------------------------------
_NVM = 13         # PFT count — standard 13-PFT pft.def deployment
_NLITT = 2        # litter pools (metabolic, structural)
_NLEVS = 2        # litter levels (above, below)
_NPARTS = 8       # biomass parts
_NELEMENTS = 1    # element types (carbon-only, ORCHIDEE 2.0)
_NBPOOLS = 7      # MatrixA carbon pools

# Source-pinned 1-based -> 0-based index conversions.
_IABOVE = 0          # iabove = 1
_IBELOW = 1          # ibelow = 2
_IMETABOLIC = 0      # imetabolic = 1
_ISTRUCTURAL = 1     # istructural = 2
_ICARBON = 0         # icarbon = 1
_ISTRUCT_ABOVE = 0   # istructural_above = 1 (MatrixA pool index)
_IMETAB_ABOVE = 2    # imetabolic_above = 3 (MatrixA pool index)

# Mode-flag rotation — the four mode arms (target.md §4). Each row pins
# (probe_id, disable_fire_i, spinup_analytic_i, ok_dgvm_i,
#  lpj_gap_const_mort_i).
_MODES = (
    ("O.fire.r1.p01", 0, 0, 1, 0),
    ("O.fire.r1.p02", 1, 0, 1, 0),
    ("O.fire.r1.p03", 0, 1, 1, 0),
    ("O.fire.r1.p04", 0, 0, 0, 1),
)

# Source-default scalar timestep — the stomate per-day timestep.
_DT = 1.0


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extent for `fire`.

    Only `npts` is runtime (the spatial-extent axis). The physical-semantic
    counts (`nvm`, `nlitt`, `nlevs`, `nparts`, `nelements`, `nbpools`) are
    module-level constants — held fixed per the per-axis record.
    """

    npts: int


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `fire` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of
    the on-wire payload-port tensor surface. `veget_cov_max` is NOT a field
    (dropped body-inactive INTENT(in) port; the round-002 probe omits it).
    """

    # scalar header port
    dt: PortValue
    # INTENT(in) payload ports (probe READ order)
    litterpart: PortValue
    litterhum_daily: PortValue
    t2m_daily: PortValue
    lignin_struc: PortValue
    # INTENT(inout) payload ports (probe READ order)
    fireindex: PortValue
    firelitter: PortValue
    biomass: PortValue
    ind: PortValue
    litter: PortValue
    dead_leaves: PortValue
    bm_to_litter: PortValue
    MatrixA: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    disable_fire_i: int
    spinup_analytic_i: int
    ok_dgvm_i: int
    lpj_gap_const_mort_i: int
    _extent: SpatialExtent

    # Probe READ order for the argv-binary distributor (12 payload ports).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "litterpart", "litterhum_daily", "t2m_daily", "lignin_struc",
        "fireindex", "firelitter", "biomass", "ind",
        "litter", "dead_leaves", "bm_to_litter", "MatrixA",
    )


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `fire` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    if npts <= 0:
        raise ValueError(f"SpatialExtent.npts must be positive, got {npts}")
    probe_id, disable_i, spinup_i, ok_dgvm_i, gap_i = (
        _MODES[draw_index % len(_MODES)])

    # ----- (npts, nvm, nlitt) litterpart -- fraction in [0, 1] -----
    litterpart = rng.uniform(0.0, 1.0, size=(npts, _NVM, _NLITT))

    # ----- (npts,) per-cell drivers -- random_iid -----
    litterhum_daily = rng.uniform(0.0, 1.0, size=(npts,))
    t2m_daily = rng.uniform(263.0, 313.0, size=(npts,))

    # ----- (npts, nvm, nlevs) lignin_struc -- random_iid -----
    lignin_struc = rng.uniform(0.05, 0.45, size=(npts, _NVM, _NLEVS))

    # ----- (npts, nvm) inout state -- random_iid -----
    fireindex = rng.uniform(0.0, 0.7, size=(npts, _NVM))
    firelitter = rng.uniform(50.0, 400.0, size=(npts, _NVM))
    ind = rng.uniform(5.0, 25.0, size=(npts, _NVM))

    # ----- (npts, nvm, nparts, nelements) biomass + bm_to_litter --
    # random_structured: the carbon element slot carries the physical draw.
    biomass = np.zeros((npts, _NVM, _NPARTS, _NELEMENTS), dtype=np.float64)
    biomass[:, :, :, _ICARBON] = rng.uniform(10.0, 200.0, size=(npts, _NVM, _NPARTS))
    bm_to_litter = np.zeros((npts, _NVM, _NPARTS, _NELEMENTS), dtype=np.float64)
    bm_to_litter[:, :, :, _ICARBON] = rng.uniform(0.0, 1.5, size=(npts, _NVM, _NPARTS))

    # ----- (npts, nlitt, nvm, nlevs, nelements) litter --
    # random_structured: iabove slots carry the burnable-litter range
    # [50, 350]; ibelow slots carry [10, 100] for source-INTENT parity.
    litter = np.zeros((npts, _NLITT, _NVM, _NLEVS, _NELEMENTS), dtype=np.float64)
    litter[:, _IMETABOLIC, :, _IABOVE, _ICARBON] = rng.uniform(
        50.0, 350.0, size=(npts, _NVM))
    litter[:, _ISTRUCTURAL, :, _IABOVE, _ICARBON] = rng.uniform(
        50.0, 350.0, size=(npts, _NVM))
    litter[:, _IMETABOLIC, :, _IBELOW, _ICARBON] = rng.uniform(
        10.0, 100.0, size=(npts, _NVM))
    litter[:, _ISTRUCTURAL, :, _IBELOW, _ICARBON] = rng.uniform(
        10.0, 100.0, size=(npts, _NVM))

    # ----- (npts, nvm, nlitt) dead_leaves -- random_iid -----
    dead_leaves = rng.uniform(0.0, 30.0, size=(npts, _NVM, _NLITT))

    # ----- (npts, nvm, nbpools, nbpools) MatrixA --
    # random_structured: identity matrix + small N(0, 0.01) jitter on the
    # two pools the body reads-and-writes under spinup_analytic.
    MatrixA = np.zeros((npts, _NVM, _NBPOOLS, _NBPOOLS), dtype=np.float64)
    diag = np.arange(_NBPOOLS)
    MatrixA[:, :, diag, diag] = 1.0
    MatrixA[:, :, _ISTRUCT_ABOVE, _ISTRUCT_ABOVE] = (
        1.0 + 0.01 * rng.standard_normal(size=(npts, _NVM)))
    MatrixA[:, :, _IMETAB_ABOVE, _IMETAB_ABOVE] = (
        1.0 + 0.01 * rng.standard_normal(size=(npts, _NVM)))

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(_DT, dtype=np.float64), (), None),
        litterpart=pv(litterpart, ("npts", "nvm", "nlitt"), "1"),
        litterhum_daily=pv(litterhum_daily, ("npts",), "1"),
        t2m_daily=pv(t2m_daily, ("npts",), "K"),
        lignin_struc=pv(lignin_struc, ("npts", "nvm", "nlevs"), "gC gC-1"),
        fireindex=pv(fireindex, ("npts", "nvm"), "1"),
        firelitter=pv(firelitter, ("npts", "nvm"), "gC m-2"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        litter=pv(litter, ("npts", "nlitt", "nvm", "nlevs", "nelements"), "gC m-2"),
        dead_leaves=pv(dead_leaves, ("npts", "nvm", "nlitt"), "gC m-2"),
        bm_to_litter=pv(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        MatrixA=pv(MatrixA, ("npts", "nvm", "nbpools", "nbpools"), "gC m-2 day-1"),
        probe_id=probe_id,
        disable_fire_i=disable_i,
        spinup_analytic_i=spinup_i,
        ok_dgvm_i=ok_dgvm_i,
        lpj_gap_const_mort_i=gap_i,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the four `_MODES` rows binds the tuple
    `(disable_fire, spinup_analytic, ok_dgvm, lpj_gap_const_mort)`. The same
    `(seed, npts, mode_index)` triple always yields the same `Inputs` (PCG64
    determinism).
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
    out["disable_fire_i"] = np.int32(inp.disable_fire_i)
    out["spinup_analytic_i"] = np.int32(inp.spinup_analytic_i)
    out["ok_dgvm_i"] = np.int32(inp.ok_dgvm_i)
    out["lpj_gap_const_mort_i"] = np.int32(inp.lpj_gap_const_mort_i)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
