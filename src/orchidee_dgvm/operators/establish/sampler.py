"""Deterministic seeded input-distribution sampler for ORCHIDEE `establish`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../establish/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `_draw_one(rng, ext, idx)` API to the
atom callable contract: `run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE establish` @ `src_stomate/lpj_establish.f90:100-801`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface.

Sampler-category declaration
----------------------------
    local_stencil_graph_closure + pft_partition_coherent   (+ cell_iid base)

- `cell_iid`                    : per-cell iid uniform draws for value-channel
                                  ports.
- `local_stencil_graph_closure` : `neighbours` emitted as a deterministic
                                  Fortran-1-based 8-direction grid-wrap table
                                  (closure-staged topology, not drawn).
- `pft_partition_coherent`      : per-cell `veget_cov_max` slices sum to a
                                  within-cell natural-fraction budget <= 0.65
                                  over PFTs 1,2,3, via deterministic repair.

Data protocol
-------------
The sampler emits pure numpy ndarrays. Each port value carries `data` / `dims`
/ `units` metadata in a `PortValue`. The `Inputs` frozen dataclass keys ports
by name. Wire-format encoding (big-endian binary stdin) is the separate
distributor's job (`distributor_binary_be.py`); the sampler is
wire-format-agnostic.

Mode binding
------------
Three swept boolean flags `(ok_dgvm, treat_expansion, ok_herbivores)` rotated
through the four `_MODES` rows p01..p04 (the closed-G witness pattern).
`lpj_gap_const_mort` is not in the binding — the `establish` body does not
branch on it.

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
_NLEAFAGES = 4     # leaf-age classes — constantes_var.f90:150
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements (carbon only) — constantes_var.f90:185

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the original sweep ran across these four values).
_NPTS_SWEEP = (1, 4, 16, 64)

# Mode-flag rotation — the closed-G `_MODES` witness pattern.
# Each row pins (probe_id, ok_dgvm, treat_expansion, ok_herbivores).
_MODES = (
    ("establish.p01", 1, 0, 0),
    ("establish.p02", 1, 1, 0),
    ("establish.p03", 0, 0, 0),
    ("establish.p04", 1, 0, 1),
)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `establish`.

    `npts`     — horizontal land-domain cell count (free axis at the Execution
                 layer).
    `NbNeighb` — neighbour-table arity. Held fixed at 8: the source aborts via
                 `ipslerr` if `NbNeighb /= 8` (`lpj_establish.f90:376`).
    """

    npts: int
    NbNeighb: int = 8


@dataclass(frozen=True)
class PortValue:
    """A single emitted port value: ndarray `data` plus attached metadata."""

    data: np.ndarray
    dims: tuple[str, ...]
    units: str | None


@dataclass(frozen=True)
class Inputs:
    """Populated `establish` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of the
    on-wire payload-port tensor surface. `avail_grass` is NOT a field (dropped
    body-inactive INTENT(in) port).
    """

    # scalar header port
    dt: PortValue
    # INTENT(in) payload ports (probe READ order)
    PFTpresent: PortValue
    regenerate: PortValue
    neighbours: PortValue
    resolution: PortValue
    need_adjacent: PortValue
    herbivores: PortValue
    precip_annual: PortValue
    gdd0: PortValue
    lm_lastyearmax: PortValue
    cn_ind: PortValue
    lai: PortValue
    avail_tree: PortValue
    npp_longterm: PortValue
    veget_cov_max: PortValue
    mortality: PortValue
    # INTENT(inout) payload ports (probe READ order)
    leaf_age: PortValue
    leaf_frac: PortValue
    ind: PortValue
    biomass: PortValue
    age: PortValue
    everywhere: PortValue
    co2_to_bm: PortValue
    woodmass_ind: PortValue
    bm_to_litter: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    ok_dgvm: int
    treat_expansion: int
    ok_herbivores: int
    _extent: SpatialExtent

    # Probe READ order for the binary big-endian distributor.
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "PFTpresent", "regenerate", "neighbours", "resolution", "need_adjacent",
        "herbivores", "precip_annual", "gdd0", "lm_lastyearmax", "cn_ind",
        "lai", "avail_tree", "npp_longterm", "veget_cov_max", "mortality",
        "leaf_age", "leaf_frac", "ind", "biomass", "age", "everywhere",
        "co2_to_bm", "woodmass_ind", "bm_to_litter",
    )


def _neighbours_fortran_1based(npts: int, nbg: int) -> np.ndarray:
    """Deterministic Fortran-1-based 8-direction grid-wrap neighbour table.

    `local_stencil_graph_closure` topology: directions {1,3,5,7} carry the
    +1 / -1 grid-wrap neighbour (1-based cell index in 1..npts); directions
    {2,4,6,8} carry 0 (the Fortran no-neighbour marker — the body's
    `neighbours(i,k) > 0` guard at `lpj_establish.f90:398-410` skips them).
    The topology is staged, not drawn.
    """
    neigh = np.zeros((npts, nbg), dtype=np.int32)
    for i in range(npts):
        plus = i + 2 if i < npts - 1 else 1     # +1 wrap, 1-based
        minus = i if i > 0 else npts            # -1 wrap, 1-based
        neigh[i, 0] = plus       # direction 1
        neigh[i, 2] = plus       # direction 3
        neigh[i, 4] = minus      # direction 5
        neigh[i, 6] = minus      # direction 7
    return neigh


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `establish` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    nbg = ext.NbNeighb
    probe_id, ok_dgvm, treat_expansion, ok_herbivores = _MODES[draw_index % len(_MODES)]

    n2 = (npts, _NVM)
    n3 = (npts, _NVM, _NLEAFAGES)
    n4 = (npts, _NVM, _NPARTS, _NELEMENTS)

    # ---- INTENT(in) ports ----------------------------------------------------

    # PFTpresent — random_structured (pft_partition_coherent): bare slot 0
    # inactive, natural + crop slots 1..nvm-1 active.
    pftpresent = np.zeros(n2, dtype=bool)
    pftpresent[:, 1:] = True

    regenerate = rng.uniform(0.30, 0.90, n2)                       # [0,1]
    neighbours = _neighbours_fortran_1based(npts, nbg)             # 1-based topology
    resolution = np.full((npts, 2), 1.0e5, dtype=np.float64)       # 100 km grid
    need_adjacent = np.zeros(n2, dtype=bool)                       # .FALSE.
    herbivores = rng.uniform(50.0, 500.0, n2)                      # days
    precip_annual = rng.uniform(120.0, 220.0, npts)                # > precip_crit=100
    gdd0 = rng.uniform(180.0, 280.0, npts)                         # > gdd_crit_estab=150
    lm_lastyearmax = rng.uniform(30.0, 100.0, n2)                  # gC/m2
    cn_ind = rng.uniform(0.40, 1.00, n2)                           # m2
    lai = rng.uniform(0.50, 3.00, n2)                              # m2/m2
    avail_tree = rng.uniform(0.40, 0.80, npts)                     # [0,1]
    npp_longterm = rng.uniform(100.0, 300.0, n2)                   # gC/m2

    # veget_cov_max — random_structured (pft_partition_coherent): per-cell
    # natural-fraction budget <= 0.65 over PFTs 1,2,3 via deterministic repair
    # (the closed-G `scale = 0.65/sum` rescale).
    veget_cov_max = np.zeros(n2, dtype=np.float64)
    for i in range(npts):
        tree = rng.uniform(0.10, 0.25)
        grass = rng.uniform(0.10, 0.25)
        crop = rng.uniform(0.04, 0.08)
        total = tree + grass + crop
        if total > 0.65:
            scale = 0.65 / total
            tree *= scale
            grass *= scale
            crop *= scale
        veget_cov_max[i, 1] = tree
        veget_cov_max[i, 2] = grass
        veget_cov_max[i, 3] = crop

    mortality = rng.uniform(0.02, 0.10, n2)                        # [0,1]

    # ---- INTENT(inout) ports (initial state the operator reads) ---------------

    # leaf_age — deterministic_fixed: source-default per-class initial ages.
    leaf_age = np.broadcast_to(
        np.array([30.0, 90.0, 180.0, 270.0], dtype=np.float64), n3
    ).copy()
    # leaf_frac — random_structured: per-class fractions summing to 1.
    leaf_frac = np.broadcast_to(
        np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64), n3
    ).copy()

    ind = rng.uniform(0.20, 0.60, n2)                             # individuals/m2

    # biomass — random_structured: per-tree+grass-PFT per-part positive draws;
    # other PFT slots zero. Positivity matters — the source aborts via
    # `ipslerr_p` if biomass/bm_to_litter go negative (`lpj_establish.f90:730`).
    biomass = np.zeros(n4, dtype=np.float64)
    for j in (1, 2):  # tree + grass PFT slots
        for k in range(_NPARTS):
            biomass[:, j, k, 0] = rng.uniform(1.0, 3.0, npts) * (1.0 + 0.05 * k)

    age = rng.uniform(8.0, 18.0, n2)                              # years
    everywhere = rng.uniform(0.20, 0.80, n2)                      # [0,1]
    co2_to_bm = np.zeros(n2, dtype=np.float64)                    # accumulator
    woodmass_ind = np.full(n2, 5.0, dtype=np.float64)             # gC/m2

    bm_to_litter = np.zeros(n4, dtype=np.float64)
    for j in (1, 2):
        for k in range(_NPARTS):
            bm_to_litter[:, j, k, 0] = rng.uniform(0.50, 1.50, npts)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(365.0, dtype=np.float64), (), "d"),
        PFTpresent=pv(pftpresent, ("npts", "nvm"), None),
        regenerate=pv(regenerate, ("npts", "nvm"), None),
        neighbours=pv(neighbours, ("npts", "NbNeighb"), None),
        resolution=pv(resolution, ("npts", "axis2"), "m"),
        need_adjacent=pv(need_adjacent, ("npts", "nvm"), None),
        herbivores=pv(herbivores, ("npts", "nvm"), "d"),
        precip_annual=pv(precip_annual, ("npts",), "mm yr-1"),
        gdd0=pv(gdd0, ("npts",), "degC d"),
        lm_lastyearmax=pv(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        lai=pv(lai, ("npts", "nvm"), "m2 m-2"),
        avail_tree=pv(avail_tree, ("npts",), None),
        npp_longterm=pv(npp_longterm, ("npts", "nvm"), "gC m-2"),
        veget_cov_max=pv(veget_cov_max, ("npts", "nvm"), None),
        mortality=pv(mortality, ("npts", "nvm"), None),
        leaf_age=pv(leaf_age, ("npts", "nvm", "nleafages"), "d"),
        leaf_frac=pv(leaf_frac, ("npts", "nvm", "nleafages"), None),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        age=pv(age, ("npts", "nvm"), "yr"),
        everywhere=pv(everywhere, ("npts", "nvm"), None),
        co2_to_bm=pv(co2_to_bm, ("npts", "nvm"), "gC m-2 d-1"),
        woodmass_ind=pv(woodmass_ind, ("npts", "nvm"), "gC m-2"),
        bm_to_litter=pv(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        probe_id=probe_id,
        ok_dgvm=ok_dgvm,
        treat_expansion=treat_expansion,
        ok_herbivores=ok_herbivores,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the four `_MODES` rows binds the trio
    `(ok_dgvm, treat_expansion, ok_herbivores)`. The same `(seed, npts,
    mode_index)` triple always yields the same `Inputs` (PCG64 determinism).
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
    out["ok_dgvm"] = np.int32(inp.ok_dgvm)
    out["treat_expansion"] = np.int32(inp.treat_expansion)
    out["ok_herbivores"] = np.int32(inp.ok_herbivores)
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
