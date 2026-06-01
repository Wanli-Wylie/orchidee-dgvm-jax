"""Deterministic seeded input-distribution sampler for ORCHIDEE `stomate_lcchange`.

Vendored from the contract-stress-test round-001 exploring-distributions sampler
(see resources/explorations/contract-stress-test/.../stomate_lcchange/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `_build_draw(seed, draw_index, extent)`
API to the atom callable contract: `run(seed, npts, mode_index) -> dict`.

Operator-target
---------------
`SUBROUTINE lcchange_main` @ `src_stomate/stomate_lcchange.f90:76-376`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface —
3 INTENT(in) + 20 INTENT(inout) on-wire ports + header scalars.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent

- `cell_iid`                  : per-cell iid uniform draws for value-channel
                                ports (biomass, litter, carbon, the flux /
                                product-pool age axes, per-PFT state ports).
- `pft_partition_coherent`    : `veget_cov_max_old` / `veget_cov_max_new` are
                                per-cell coverage partitions over (nvm) slots,
                                with bare PFT 0 plus vegetation slots 1..nvm-1
                                summing to <= 1 per cell. The pair is built so
                                EVERY draw spans the operator's structural
                                bands (new-establishment, total-reduction,
                                generic increase/decrease/no-change).

Mode binding
------------
`lcchange_main` has NO discrete mode flag (probing-fortran round-002 response.md
§8 note 1); it branches only on continuous input data — `delta_veg(j)` against
+/- min_stomate, `veget_cov_max_new(i,j)` against min_stomate. The sampler
therefore carries no `_MODES` rotation, and the atom callable's `mode_index`
parameter is unused except to satisfy the uniform `(seed, npts, mode_index)`
contract shared with the other seven `orchidee.*` atoms. `mode_index` is
threaded through to `_draw_one` as the per-draw `draw_index` for symmetry with
the other atoms, but it is the caller's responsibility to keep it at 0 — the
canonical Execution sets `mode_index: [0]`.

Determinism
-----------
`numpy.random.default_rng(seed)` (PCG64). Re-invoking `draw_inputs` with the
same `(seed, npts, mode_index)` triple yields byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# Provenance: probing-fortran round-002 oracle.md §3.2 — ORCHIDEE 2.0 standard
# 13-PFT deployment.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count                — pft_parameters_var.f90:37
_NPARTS = 8        # biomass components       — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements         — constantes_var.f90:185
_NLEAFAGES = 4     # leaf-age classes         — constantes_var.f90:150
_NLITT = 2         # litter pools             — constantes_var.f90:176
_NLEVS = 2         # litter levels            — constantes_var.f90:171
_NCARB = 3         # soil-carbon pools        — constantes_var.f90:182

# product-pool age axes — source body literals (DO l=0,8 / DO l=0,98).
_FLUX10_AGES = 10
_FLUX100_AGES = 100
_PROD10_AGES = 11    # 0:10
_PROD100_AGES = 101  # 0:100

# min_stomate — the branch threshold the source body compares delta_veg against
# (stomate_lcchange.f90:203, :214, :311). Provenance: round-002 oracle.md §3.4
# (constantes_var.f90:130, value 1.E-8).
_MIN_STOMATE = 1.0e-8

# Default per-call timestep for the dt_days header port. Held at 1.0 day.
_DT_DAYS = 1.0


# ---------------------------------------------------------------------------
# Spatial extent carrier.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpatialExtent:
    """Runtime + physical-semantic axes for one draw.

    `npts` is the only spatial-extent axis and is the sampler degree of
    freedom (target.md §2.0.b). The remaining axes are physical-semantic and
    held at the round-002 probe's pinned deployment counts.
    """

    npts: int
    nvm: int = _NVM
    nparts: int = _NPARTS
    nelements: int = _NELEMENTS
    nleafages: int = _NLEAFAGES
    nlitt: int = _NLITT
    nlevs: int = _NLEVS
    ncarb: int = _NCARB


# ---------------------------------------------------------------------------
# Per-port value with metadata (protocol.md §2.2 — five-component data
# protocol). `coords` and `provenance` are absent for this per-cell-iid corpus.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Port:
    data: np.ndarray
    dims: tuple
    units: Optional[str]


# ---------------------------------------------------------------------------
# The draw object — one populated port surface (protocol.md §2.1).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """One sampler draw: the 23 on-wire ports of `lcchange_main` plus the
    header scalars and draw-level metadata.

    Keyed by port name. Each port is a `Port` carrying `data` / `dims` / `units`.
    `_extent` is a scalar metadata carrier (not on-wire). The class name
    `Inputs` mirrors the closed-bundle convention used by sibling atoms; the
    original main-branch class was `Draw`.
    """

    # draw-level metadata
    seed: int
    draw_index: int
    _extent: SpatialExtent
    # header scalars
    npts: int
    dt_days: float
    # INTENT(in) ports
    bm_sapl: Port
    veget_cov_max_old: Port
    veget_cov_max_new: Port
    # INTENT(inout) ports
    biomass: Port
    ind: Port
    age: Port
    PFTpresent: Port
    senescence: Port
    when_growthinit: Port
    everywhere: Port
    co2_to_bm: Port
    bm_to_litter: Port
    turnover_daily: Port
    cn_ind: Port
    flux10: Port
    flux100: Port
    prod10: Port
    prod100: Port
    leaf_frac: Port
    npp_longterm: Port
    lm_lastyearmax: Port
    litter: Port
    carbon: Port
    # diagnostic — the per-cell structural bands hit by this draw
    bands: frozenset = field(default_factory=frozenset)

    # The on-wire port emission order — IN ports (3) then INOUT ports (20), the
    # fixed order the round-002 probe READs (round-002 oracle.md §4.2).
    WIRE_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "bm_sapl", "veget_cov_max_old", "veget_cov_max_new",
        "biomass", "ind", "age", "PFTpresent", "senescence", "when_growthinit",
        "everywhere", "co2_to_bm", "bm_to_litter", "turnover_daily", "cn_ind",
        "flux10", "flux100", "prod10", "prod100", "leaf_frac", "npp_longterm",
        "lm_lastyearmax", "litter", "carbon",
    )
    LOGICAL_PORTS: ClassVar[tuple[str, ...]] = ("PFTpresent", "senescence")


# ===========================================================================
# coverage-partition construction (pft_partition_coherent)
# ===========================================================================
def _draw_partition(rng, npts: int, nvm: int) -> np.ndarray:
    """Draw a per-cell PFT coverage partition, shape (npts, nvm), float64.

    Slot 0 is the bare-ground PFT. Vegetation slots 1..nvm-1 plus the bare
    slot sum to <= 1 per cell. Dirichlet(1..1) over nvm slots gives a unit
    simplex; an iid per-cell `total` in [0.5, 1.0] scales it so the cell's
    total covered fraction is <= 1.
    """
    simplex = rng.dirichlet(np.ones(nvm), size=npts)
    total = rng.uniform(0.5, 1.0, size=(npts, 1))
    return (simplex * total).astype(np.float64)


def _band_of_delta(delta: np.ndarray, old: np.ndarray, new: np.ndarray) -> frozenset:
    """Classify which structural bands a (npts, nvm) delta_veg pattern hits."""
    bands = set()
    d = delta[:, 1:]
    o = old[:, 1:]
    n = new[:, 1:]
    inc = d > _MIN_STOMATE
    dec = d < -_MIN_STOMATE
    nochange = np.abs(d) <= _MIN_STOMATE
    if np.any(inc):
        bands.add("band_increase")
    if np.any(dec):
        bands.add("band_decrease")
    if np.any(nochange):
        bands.add("band_no_change")
    if np.any(inc & (o < _MIN_STOMATE)):
        bands.add("band_new_establishment")
    if np.any(dec & (n < _MIN_STOMATE)):
        bands.add("band_total_reduction")
    return frozenset(bands)


def _renorm_rows_to_cap(arr: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Rescale each row of a (npts, nvm) free-slot partition so SUM(row) <=
    `cap[i]` for cell i. Deterministic, vectorised."""
    arr = np.clip(arr, 0.0, 1.0)
    s = arr.sum(axis=1, keepdims=True)
    cap_col = np.clip(cap.reshape(-1, 1), 0.0, 1.0)
    over = (s > cap_col).astype(np.float64)
    scale = np.where(s > cap_col,
                     0.999999 * cap_col / np.maximum(s, 1e-300),
                     1.0)
    return arr * scale * over + arr * (1.0 - over)


def _make_veget_pair(rng, npts: int, nvm: int, draw_index: int):
    """Construct (veget_cov_max_old, veget_cov_max_new) so EVERY draw spans
    all of the operator's structural bands while keeping both partitions
    inside the SUM(row) <= 1 invariant by construction.

    The operator (`lcchange_main`) has no mode flag; its data-driven branches
    are the structural bands. With nvm=13 PFTs there is room to exercise every
    band in a single draw on distinct PFT slots.
    """
    veg = nvm - 1

    bare = rng.uniform(0.05, 0.25, size=(npts, 1))
    nc_budget = rng.uniform(0.04, 0.12, size=(npts,))
    reserved = bare[:, 0] + nc_budget

    free_cap = np.clip(1.0 - reserved, 0.0, 1.0)
    old = _draw_partition(rng, npts, nvm)
    new = _draw_partition(rng, npts, nvm)
    old[:, 0] = 0.0
    new[:, 0] = 0.0

    j_nc = np.empty(npts, dtype=int)
    for i in range(npts):
        base = int(rng.integers(0, veg))
        j_est = 1 + base % veg
        j_red = 1 + (base + 1 + draw_index) % veg
        jnc = 1 + (base + 2 + 2 * draw_index) % veg
        while j_red == j_est:
            j_red = 1 + (j_red % veg)
        while jnc in (j_est, j_red):
            jnc = 1 + (jnc % veg)
        j_nc[i] = jnc
        old[i, j_est] = 0.0
        new[i, j_est] = 0.04 + 0.08 * rng.random()
        old[i, j_red] = 0.04 + 0.08 * rng.random()
        new[i, j_red] = 0.0
        old[i, jnc] = 0.0
        new[i, jnc] = 0.0

    old = _renorm_rows_to_cap(old, free_cap)
    new = _renorm_rows_to_cap(new, free_cap)

    old[:, 0] = bare[:, 0]
    new[:, 0] = bare[:, 0]
    for i in range(npts):
        old[i, j_nc[i]] = nc_budget[i]
        new[i, j_nc[i]] = nc_budget[i]

    return old.astype(np.float64), new.astype(np.float64)


# ===========================================================================
# value-channel draws (cell_iid)
# ===========================================================================
def _nonneg(rng, shape, lo: float, hi: float) -> np.ndarray:
    """iid uniform draw on [lo, hi], lo >= 0 — a nonnegative value channel."""
    return rng.uniform(lo, hi, size=shape).astype(np.float64)


def _leaf_frac(rng, npts: int, nvm: int, nleafages: int) -> np.ndarray:
    """leaf_frac (npts, nvm, nleafages): per-(cell,PFT) simplex summing to 1
    over the leaf-age axis."""
    simplex = rng.dirichlet(np.ones(nleafages), size=(npts, nvm))
    return simplex.astype(np.float64)


# ===========================================================================
# the draw callable — sibling-internal interface
# ===========================================================================
def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `lcchange_main` port surface.

    `draw_index` rotates the per-cell forced-band slot selection so successive
    draws (under different `mode_index` values) exercise distinct PFT slots.
    For this atom the canonical Execution holds `mode_index=0`, so a single
    rotation is used; the parameter is kept for symmetry with sibling atoms.
    """
    npts = ext.npts
    nvm = ext.nvm

    # --- coverage partitions (pft_partition_coherent) ---
    old, new = _make_veget_pair(rng, npts, nvm, draw_index)
    delta = new - old
    bands = _band_of_delta(delta, old, new)

    # --- INTENT(in) value channels (cell_iid) ---
    bm_sapl = _nonneg(rng, (nvm, ext.nparts, ext.nelements), 0.0, 2.0)

    # --- INTENT(inout) value channels (cell_iid) ---
    biomass = _nonneg(rng, (npts, nvm, ext.nparts, ext.nelements), 0.0, 5.0)
    ind = _nonneg(rng, (npts, nvm), 0.0, 3.0)
    age = _nonneg(rng, (npts, nvm), 0.0, 50.0)
    when_growthinit = _nonneg(rng, (npts, nvm), 0.0, 60.0)
    everywhere = _nonneg(rng, (npts, nvm), 0.0, 1.0)
    co2_to_bm = _nonneg(rng, (npts, nvm), 0.0, 1.0)
    bm_to_litter = _nonneg(rng, (npts, nvm, ext.nparts, ext.nelements), 0.0, 1.0)
    turnover_daily = _nonneg(rng, (npts, nvm, ext.nparts, ext.nelements), 0.0, 0.5)
    cn_ind = _nonneg(rng, (npts, nvm), 0.0, 2.0)
    flux10 = _nonneg(rng, (npts, _FLUX10_AGES), 0.0, 1.0)
    flux100 = _nonneg(rng, (npts, _FLUX100_AGES), 0.0, 0.2)
    prod10 = _nonneg(rng, (npts, _PROD10_AGES), 0.0, 5.0)
    prod100 = _nonneg(rng, (npts, _PROD100_AGES), 0.0, 5.0)
    npp_longterm = _nonneg(rng, (npts, nvm), 0.0, 15.0)
    lm_lastyearmax = _nonneg(rng, (npts, nvm), 0.0, 3.0)
    litter = _nonneg(rng, (npts, _NLITT, nvm, _NLEVS, ext.nelements), 0.0, 1.0)
    carbon = _nonneg(rng, (npts, _NCARB, nvm), 0.0, 5.0)
    leaf_frac = _leaf_frac(rng, npts, nvm, ext.nleafages)

    # --- logical ports ---
    PFTpresent = old > _MIN_STOMATE
    senescence = rng.random((npts, nvm)) < 0.3

    return Inputs(
        seed=0,           # set by draw_inputs
        draw_index=draw_index,
        _extent=ext,
        npts=npts,
        dt_days=_DT_DAYS,
        bm_sapl=Port(bm_sapl, ("nvm", "nparts", "nelements"), "gC individual-1"),
        veget_cov_max_old=Port(old, ("npts", "nvm"), "1"),
        veget_cov_max_new=Port(new, ("npts", "nvm"), "1"),
        biomass=Port(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        ind=Port(ind, ("npts", "nvm"), "m-2"),
        age=Port(age, ("npts", "nvm"), "years"),
        PFTpresent=Port(PFTpresent, ("npts", "nvm"), None),
        senescence=Port(senescence, ("npts", "nvm"), None),
        when_growthinit=Port(when_growthinit, ("npts", "nvm"), "days"),
        everywhere=Port(everywhere, ("npts", "nvm"), "1"),
        co2_to_bm=Port(co2_to_bm, ("npts", "nvm"), "gC m-2 day-1"),
        bm_to_litter=Port(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2 day-1"),
        turnover_daily=Port(turnover_daily, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        cn_ind=Port(cn_ind, ("npts", "nvm"), "m2"),
        flux10=Port(flux10, ("npts", "flux10_ages"), "gC m-2"),
        flux100=Port(flux100, ("npts", "flux100_ages"), "gC m-2"),
        prod10=Port(prod10, ("npts", "prod10_ages"), "gC m-2"),
        prod100=Port(prod100, ("npts", "prod100_ages"), "gC m-2"),
        leaf_frac=Port(leaf_frac, ("npts", "nvm", "nleafages"), "1"),
        npp_longterm=Port(npp_longterm, ("npts", "nvm"), "gC m-2 year-1"),
        lm_lastyearmax=Port(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        litter=Port(litter, ("npts", "nlitt", "nvm", "nlevs", "nelements"), "gC m-2"),
        carbon=Port(carbon, ("npts", "ncarb", "nvm"), "gC m-2"),
        bands=bands,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `lcchange_main` has no discrete mode flag, so `mode_index` does not select a
    distinct sub-computation. It is threaded through to `_draw_one` as a
    `draw_index` for symmetry with the other seven `orchidee.*` atoms; the
    canonical Execution holds it at 0.

    The same `(seed, npts, mode_index)` triple always yields the same `Inputs`
    (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    inp = _draw_one(rng, ext, int(mode_index))
    # patch in the seed (the dataclass is frozen — rebuild via dataclasses.replace).
    return Inputs(
        seed=int(seed),
        draw_index=inp.draw_index,
        _extent=inp._extent,
        npts=inp.npts,
        dt_days=inp.dt_days,
        bm_sapl=inp.bm_sapl,
        veget_cov_max_old=inp.veget_cov_max_old,
        veget_cov_max_new=inp.veget_cov_max_new,
        biomass=inp.biomass,
        ind=inp.ind,
        age=inp.age,
        PFTpresent=inp.PFTpresent,
        senescence=inp.senescence,
        when_growthinit=inp.when_growthinit,
        everywhere=inp.everywhere,
        co2_to_bm=inp.co2_to_bm,
        bm_to_litter=inp.bm_to_litter,
        turnover_daily=inp.turnover_daily,
        cn_ind=inp.cn_ind,
        flux10=inp.flux10,
        flux100=inp.flux100,
        prod10=inp.prod10,
        prod100=inp.prod100,
        leaf_frac=inp.leaf_frac,
        npp_longterm=inp.npp_longterm,
        lm_lastyearmax=inp.lm_lastyearmax,
        litter=inp.litter,
        carbon=inp.carbon,
        bands=inp.bands,
    )


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + scalars.

    Lands cleanly as an `npz` artifact. Scalars are kept as 0-d numpy scalars
    for npz packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.WIRE_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    out["dt_days"] = np.float64(inp.dt_days)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    out["seed"] = np.int32(inp.seed)
    out["draw_index"] = np.int32(inp.draw_index)
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
