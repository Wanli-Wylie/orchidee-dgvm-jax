"""Shared-state sampler for the ORCHIDEE DGVM-STOMATE chain.

Authors the shared-state schema: the chain stage list, what fields flow
into the chain at entry, what passes between stages, what exits as the
final state. Both `jax_route.py` and `oracle.py` consume this schema.

The contract is `shared_state.md` (version 1.0). This module implements
its §1 (32-field ChainEntryState), §3 (full-ChainState emission set at
every stage), and the deterministic chain-entry draw ported from
round-005's `sampler/generator.py:make_chain_entry_state`.

References:
    resources/explorations/v1-archived/K-operator-composition/rounds/
        round-005/outputs/sampler/generator.py
            (main branch; defines make_chain_entry_state and emit_stdin)
    resources/explorations/v1-archived/K-operator-composition/rounds/
        round-005/outputs/composition/jax_composer.py
            (main branch; the monolithic reference composer — DO NOT
             vendor; use as ground truth for state-passing semantics)
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Chain structure (concrete, from round-005)
# ---------------------------------------------------------------------------

CHAIN_STAGES: tuple[str, ...] = (
    "fire",
    "kill_fire",
    "gap",
    "kill_gap",
    "light",
    "kill_light",
    "establish",
    "crown",
    "cover",
)
"""The 9 CALL sites in execution order. Used as stage_00 .. stage_08
suffixes in artifact naming."""

LEAF_OPERATORS: tuple[str, ...] = (
    "fire", "kill", "gap", "light", "establish", "crown", "cover",
)
"""The 7 unique subroutines the 9 CALL sites invoke. Each must
correspond to a leaf atom under atoms/orchidee/<op>/jax_op.py."""

ABSORBED_LEAVES: tuple[str, ...] = (
    "fire", "kill", "gap", "light", "establish", "crown", "cover",
)
"""Leaf JAX atoms already absorbed on this branch — all 7 unique
operators are now present under atoms/orchidee/<op>/."""

MISSING_LEAVES: tuple[str, ...] = ()
"""Leaf JAX atoms that must be absorbed before the chain is runnable.
Empty: the Phase A absorption sprint completed for all 7 unique
operators (fire, kill, gap, light, establish, crown, cover)."""


# ---------------------------------------------------------------------------
# Dimensional constants (must match probe_chain.F90 and
# jax_composer.py:164-172).
# ---------------------------------------------------------------------------

NVM = 13
NPARTS = 8
NELEMENTS = 1
NLITT = 2
NLEVS = 2
NLEAFAGES = 4
NCARB = 3
NBPOOLS = 7
NBNEIGHB = 8

# 0-based pool / part / element / level indices (mirror round-005 sampler).
ICARBON = 0
IBARE = 0
IMETABOLIC, ISTRUCTURAL = 0, 1
IABOVE, IBELOW = 0, 1
# MatrixA pool indices that fire's spinup-analytic branch updates.
IMETAB_ABOVE = 2
ISTRUCT_ABOVE = 0


# ---------------------------------------------------------------------------
# Shared-state schema — 32-field ChainEntryState (shared_state.md §1).
#
# Field declaration order matches shared_state.md §1 row order (1..32):
# the §1 canonical layout for the entry-state dataclass. The
# stage_field_names() tuple uses the §3 canonical order (which differs
# from §1 ordering); both are documented in shared_state.md.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChainEntryState:
    """Shape-correct, dtype-correct chain-entry state (shared_state.md §1).

    All array fields are numpy ndarrays (host-side). `jax_route.py`
    converts them with `jnp.asarray(...)` on the kernel side; this
    sampler is JAX-independent.

    Booleans (`PFTpresent`, `senescence`) are numpy `bool_` arrays;
    reals are `float64`. No silent casting on construction.

    The two scalar fields (`npts`, `treat_expansion`) are book-keeping
    only — they record the draw parameters and are NOT part of the
    32-field ChainState emission set.
    """

    # bookkeeping (not part of the 32-field ChainState emission set)
    npts: int
    treat_expansion: bool

    # --- §1 fields in declared order (1..32) ---

    # 1-2. boolean rank-2
    PFTpresent: np.ndarray            # (npts, nvm) bool
    senescence: np.ndarray            # (npts, nvm) bool

    # 3-22. float64 rank-2 (npts, nvm)
    RIP_time: np.ndarray              # (npts, nvm)
    age: np.ndarray                   # (npts, nvm)
    when_growthinit: np.ndarray       # (npts, nvm)
    everywhere: np.ndarray            # (npts, nvm)
    cn_ind: np.ndarray                # (npts, nvm)
    ind: np.ndarray                   # (npts, nvm)
    fireindex: np.ndarray             # (npts, nvm)
    firelitter: np.ndarray            # (npts, nvm)
    veget_cov_max: np.ndarray         # (npts, nvm)
    veget_lastlight: np.ndarray       # (npts, nvm)
    woodmass_ind: np.ndarray          # (npts, nvm)
    co2_to_bm: np.ndarray             # (npts, nvm)
    resp_hetero: np.ndarray           # (npts, nvm)
    resp_hetero_litter: np.ndarray    # (npts, nvm)
    resp_hetero_soil: np.ndarray      # (npts, nvm)
    resp_maint: np.ndarray            # (npts, nvm)
    resp_growth: np.ndarray           # (npts, nvm)
    gpp_daily: np.ndarray             # (npts, nvm)
    height: np.ndarray                # (npts, nvm)
    lai: np.ndarray                   # (npts, nvm)

    # 23-24. rank-4 (npts, nvm, nparts, nelements)
    biomass: np.ndarray
    bm_to_litter: np.ndarray

    # 25-26. rank-3 (npts, nvm, nleafages)
    leaf_age: np.ndarray
    leaf_frac: np.ndarray

    # 27. rank-5 (npts, nlitt, nvm, nlevs, nelements)
    litter: np.ndarray

    # 28. rank-3 (npts, nvm, nlitt)
    dead_leaves: np.ndarray

    # 29. rank-4 (npts, nvm, nbpools, nbpools)
    MatrixA: np.ndarray

    # 30. rank-3 (npts, ncarb, nvm) — note unusual axis order
    carbon: np.ndarray

    # 31. rank-4 (npts, nvm, nparts, nelements)
    turnover_daily: np.ndarray

    # 32. rank-2 (npts, nvm)
    npp_longterm: np.ndarray


# Tuple of the 32 ChainState field names in declared (§1) order. Used
# by `_entry_state_to_dict` and by callers that need the dataclass
# field set excluding bookkeeping scalars.
_CHAINSTATE_FIELDS_DECLARED: tuple[str, ...] = (
    "PFTpresent", "senescence",
    "RIP_time", "age", "when_growthinit", "everywhere",
    "cn_ind", "ind", "fireindex", "firelitter",
    "veget_cov_max", "veget_lastlight", "woodmass_ind", "co2_to_bm",
    "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
    "resp_maint", "resp_growth", "gpp_daily", "height", "lai",
    "biomass", "bm_to_litter",
    "leaf_age", "leaf_frac",
    "litter", "dead_leaves", "MatrixA",
    "carbon", "turnover_daily", "npp_longterm",
)
assert len(_CHAINSTATE_FIELDS_DECLARED) == 32

# Canonical per-stage emission order (shared_state.md §3 recommended
# order). The full 32-field tuple is returned at every stage boundary;
# `stage_field_names(stage)` returns this verbatim regardless of stage.
_STAGE_FIELD_NAMES_CANONICAL: tuple[str, ...] = (
    "PFTpresent", "senescence", "RIP_time", "age", "when_growthinit",
    "everywhere", "cn_ind", "ind", "fireindex", "firelitter",
    "biomass", "bm_to_litter", "leaf_age", "leaf_frac", "litter",
    "dead_leaves", "MatrixA", "veget_cov_max", "veget_lastlight",
    "woodmass_ind", "co2_to_bm", "carbon", "turnover_daily",
    "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
    "resp_maint", "resp_growth", "gpp_daily", "height",
    "npp_longterm", "lai",
)
assert len(_STAGE_FIELD_NAMES_CANONICAL) == 32
assert set(_STAGE_FIELD_NAMES_CANONICAL) == set(_CHAINSTATE_FIELDS_DECLARED)


def stage_field_names(stage: str) -> tuple[str, ...]:
    """Names of the fields that constitute the post-stage state for `stage`.

    Per shared_state.md §3: each stage is shape-preserving on
    ChainState — every leaf returns the full ChainState pytree, so the
    emission set at every stage boundary is the full 32-field
    ChainState. The per-stage WRITTEN tuples in §2 are a subset used
    by per-field divergence attribution; they are NOT the emission set.

    Returns the same 32-element tuple in the §3 canonical order
    regardless of `stage`. Raises ``ValueError`` if `stage` is not in
    :data:`CHAIN_STAGES`.
    """
    if stage not in CHAIN_STAGES:
        raise ValueError(
            f"unknown chain stage: {stage!r}; valid stages are {CHAIN_STAGES}"
        )
    return _STAGE_FIELD_NAMES_CANONICAL


# ---------------------------------------------------------------------------
# Deterministic chain-entry draw (ported from round-005
# sampler/generator.py:make_chain_entry_state).
#
# Departures from the reference:
#   * RNG entry uses `numpy.random.default_rng(seed)` directly (no
#     "+2000" offset). This is the locked sampler convention.
#   * Returns a ChainEntryState dataclass instance instead of the
#     round-005 dict-of-everything (which also carried forcings,
#     diagnostics, and PFT-table closures that are not part of
#     ChainState). The forcings/closures live in ChainInputs and are
#     supplied by jax_route/oracle, not by this sampler.
#   * `treat_expansion` is accepted for API symmetry with jax_route /
#     oracle but does NOT affect the draw (it is a chain-mode flag, not
#     a state field).
# ---------------------------------------------------------------------------

def draw_entry_state(
    seed: int,
    npts: int,
    treat_expansion: bool,
) -> ChainEntryState:
    """Deterministic chain-entry state from `(seed, npts, treat_expansion)`.

    Locked convention: a fresh ``numpy.random.default_rng(seed)`` per
    call (no shared RNG state across draws). Same `seed` and `npts`
    produces bit-identical arrays.

    All array fields are numpy (host-side); jax conversion happens in
    `jax_route.py`. `PFTpresent` and `senescence` are bool; all other
    arrays are float64.
    """
    rng = np.random.default_rng(seed)

    def _u(lo: float, hi: float, shape) -> np.ndarray:
        return rng.uniform(lo, hi, shape).astype(np.float64)

    # ----- rank-2 (npts, nvm) reals -------------------------------------
    lai = _u(0.5, 3.0, (npts, NVM))
    cn_ind = _u(0.4, 1.0, (npts, NVM))
    ind = _u(0.2, 0.6, (npts, NVM))
    fireindex = _u(0.0, 0.7, (npts, NVM))
    firelitter = _u(50.0, 400.0, (npts, NVM))
    RIP_time = _u(0.0, 100.0, (npts, NVM))
    age = _u(8.0, 18.0, (npts, NVM))
    when_growthinit = _u(0.0, 365.0, (npts, NVM))
    everywhere = _u(0.2, 0.8, (npts, NVM))
    npp_longterm = _u(100.0, 300.0, (npts, NVM))

    # ----- biomass / bm_to_litter (rank-4) -------------------------------
    biomass = np.zeros((npts, NVM, NPARTS, NELEMENTS), dtype=np.float64)
    for j in range(1, NVM):
        for k in range(NPARTS):
            biomass[:, j, k, ICARBON] = (
                rng.uniform(1.0, 5.0, npts) * (1.0 + 0.05 * k)
            )
    bm_to_litter = np.zeros(
        (npts, NVM, NPARTS, NELEMENTS), dtype=np.float64,
    )

    # ----- litter (rank-5) ----------------------------------------------
    litter = np.zeros((npts, NLITT, NVM, NLEVS, NELEMENTS), dtype=np.float64)
    litter[:, IMETABOLIC, :, IABOVE, ICARBON] = rng.uniform(
        50.0, 350.0, (npts, NVM),
    )
    litter[:, ISTRUCTURAL, :, IABOVE, ICARBON] = rng.uniform(
        50.0, 350.0, (npts, NVM),
    )
    litter[:, IMETABOLIC, :, IBELOW, ICARBON] = rng.uniform(
        10.0, 100.0, (npts, NVM),
    )
    litter[:, ISTRUCTURAL, :, IBELOW, ICARBON] = rng.uniform(
        10.0, 100.0, (npts, NVM),
    )

    # ----- dead_leaves (rank-3) -----------------------------------------
    dead_leaves = _u(0.0, 30.0, (npts, NVM, NLITT))

    # ----- MatrixA (rank-4) — identity + small jitter on two pools ------
    MatrixA = np.zeros((npts, NVM, NBPOOLS, NBPOOLS), dtype=np.float64)
    diag = np.arange(NBPOOLS)
    MatrixA[:, :, diag, diag] = 1.0
    MatrixA[:, :, ISTRUCT_ABOVE, ISTRUCT_ABOVE] = (
        1.0 + 0.01 * rng.standard_normal((npts, NVM))
    )
    MatrixA[:, :, IMETAB_ABOVE, IMETAB_ABOVE] = (
        1.0 + 0.01 * rng.standard_normal((npts, NVM))
    )

    # ----- booleans ------------------------------------------------------
    senescence = rng.random((npts, NVM)) < 0.5
    PFTpresent = rng.random((npts, NVM)) < 0.85
    PFTpresent[:, IBARE] = False

    # ----- veget_cov_max (partition-coherent per cell) ------------------
    veget_cov_max = np.zeros((npts, NVM), dtype=np.float64)
    AG_PFTS = (11, 12)
    NAT_PFTS = tuple(range(1, 11))
    for i in range(npts):
        for j in AG_PFTS:
            veget_cov_max[i, j] = 0.025
        target_nat = float(rng.uniform(0.35, 0.7))
        weights = rng.dirichlet(np.full(len(NAT_PFTS), 1.5))
        for k, j in enumerate(NAT_PFTS):
            veget_cov_max[i, j] = float(target_nat * weights[k])
        total_nonbare = sum(
            veget_cov_max[i, j] for j in NAT_PFTS + AG_PFTS
        )
        veget_cov_max[i, IBARE] = max(0.0, 1.0 - total_nonbare)

    # ----- leaf_age / leaf_frac (rank-3) --------------------------------
    leaf_age = np.broadcast_to(
        np.array([30.0, 90.0, 180.0, 270.0], dtype=np.float64),
        (npts, NVM, NLEAFAGES),
    ).copy()
    leaf_frac = np.broadcast_to(
        np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64),
        (npts, NVM, NLEAFAGES),
    ).copy()

    # ----- veget_lastlight (rank-2) -------------------------------------
    veget_lastlight = np.clip(cn_ind * ind * 0.5, 0.0, 1.0)

    # ----- co2_to_bm / woodmass_ind (rank-2) ----------------------------
    co2_to_bm = np.zeros((npts, NVM), dtype=np.float64)
    woodmass_ind = np.full((npts, NVM), 5.0, dtype=np.float64)

    # ----- turnover_daily (rank-4) --------------------------------------
    turnover_daily = _u(0.0, 0.05, (npts, NVM, NPARTS, NELEMENTS))

    # ----- carbon (rank-3, axis order (npts, ncarb, nvm)) ---------------
    carbon = _u(0.1, 5.0, (npts, NCARB, NVM))

    # ----- respiration / gpp (rank-2) -----------------------------------
    resp_hetero = _u(0.02, 0.06, (npts, NVM))
    resp_hetero_litter = _u(0.01, 0.04, (npts, NVM))
    resp_hetero_soil = _u(0.01, 0.04, (npts, NVM))
    resp_maint = _u(0.01, 0.04, (npts, NVM))
    resp_growth = _u(0.01, 0.04, (npts, NVM))
    gpp_daily = _u(0.2, 0.8, (npts, NVM))

    # ----- height (rank-2, crown updates downstream) --------------------
    height = np.zeros((npts, NVM), dtype=np.float64)

    return ChainEntryState(
        npts=int(npts),
        treat_expansion=bool(treat_expansion),
        # §1 row 1-2
        PFTpresent=PFTpresent,
        senescence=senescence,
        # §1 row 3-22
        RIP_time=RIP_time,
        age=age,
        when_growthinit=when_growthinit,
        everywhere=everywhere,
        cn_ind=cn_ind,
        ind=ind,
        fireindex=fireindex,
        firelitter=firelitter,
        veget_cov_max=veget_cov_max,
        veget_lastlight=veget_lastlight,
        woodmass_ind=woodmass_ind,
        co2_to_bm=co2_to_bm,
        resp_hetero=resp_hetero,
        resp_hetero_litter=resp_hetero_litter,
        resp_hetero_soil=resp_hetero_soil,
        resp_maint=resp_maint,
        resp_growth=resp_growth,
        gpp_daily=gpp_daily,
        height=height,
        lai=lai,
        # §1 row 23-32
        biomass=biomass,
        bm_to_litter=bm_to_litter,
        leaf_age=leaf_age,
        leaf_frac=leaf_frac,
        litter=litter,
        dead_leaves=dead_leaves,
        MatrixA=MatrixA,
        carbon=carbon,
        turnover_daily=turnover_daily,
        npp_longterm=npp_longterm,
    )


def _entry_state_to_dict(entry: ChainEntryState) -> dict[str, Any]:
    """Flatten a ChainEntryState into a dict-of-ndarrays for npz landing.

    Returns only the 32 ChainState fields (the bookkeeping scalars
    ``npts`` and ``treat_expansion`` are intentionally omitted; they
    are not part of the §1 emission set and would be lossy under npz
    landing). Values are returned by reference (no copy).
    """
    return {
        name: getattr(entry, name)
        for name in _CHAINSTATE_FIELDS_DECLARED
    }


# ---------------------------------------------------------------------------
# Chain-input forcings (canonical, single source of truth)
#
# Boundary conditions threaded into the leaf kernels' INTENT(in) ports
# that live OUTSIDE ChainState (forcings, soil topology, last-year
# memory, neighbour wrap). Both jax_route.py and oracle.py MUST import
# and call this function — do not redefine in either consumer; the
# integration test fails when the two sides derive forcings
# independently.
#
# RNG seed offset is `+2000` (round-005 convention) to decouple the
# forcings RNG stream from the entry-state RNG.
# ---------------------------------------------------------------------------


def _neighbours_fortran_1based(npts: int, nbneighb: int = NBNEIGHB) -> np.ndarray:
    """Fortran 1-based 8-direction grid wrap (round-005 stencil)."""
    neigh = np.zeros((npts, nbneighb), dtype=np.int32)
    for i in range(npts):
        plus = i + 2 if i < npts - 1 else 1
        minus = i if i > 0 else npts
        neigh[i, 0] = plus
        neigh[i, 2] = plus
        neigh[i, 4] = minus
        neigh[i, 6] = minus
    return neigh


def draw_chain_inputs(seed: int, npts: int) -> dict[str, np.ndarray]:
    """Deterministic chain boundary forcings keyed by ``(seed, npts)``.

    Returns a dict containing all forcings, topology, and last-year
    memory the chain probes (JAX-side and Fortran-side) need beyond the
    ChainEntryState. Magnitudes follow round-005
    ``sampler/generator.py``.

    RNG seed offset ``+2000`` keeps this stream decoupled from the
    entry-state RNG (which uses ``seed`` directly). RNG call ORDER is
    canonical here; both consumers must rely on this function rather
    than redrawing, otherwise stage outputs will diverge across the
    chain.
    """
    rng = np.random.default_rng(int(seed) + 2000)

    def u(lo: float, hi: float, shape) -> np.ndarray:
        return rng.uniform(lo, hi, shape).astype(np.float64)

    # Call order is part of the contract; do not reorder.
    litterhum_daily = u(0.0, 1.0, npts)
    t2m_daily = u(263.0, 313.0, npts)
    t2m_min_daily = u(245.0, 285.0, npts)
    precip_annual = u(120.0, 220.0, npts)
    gdd0 = u(180.0, 280.0, npts)
    avail_tree = u(0.4, 0.8, npts)
    avail_grass = u(0.4, 0.8, npts)
    lignin_struc = u(0.05, 0.45, (npts, NVM, NLEVS))
    lm_lastyearmax = u(30.0, 100.0, (npts, NVM))
    Tmin_spring_time = u(1.0, 39.0, (npts, NVM))
    turnover_longterm = u(0.1, 2.0, (npts, NVM, NPARTS, NELEMENTS))
    regenerate = u(0.3, 0.9, (npts, NVM))
    herbivores = u(50.0, 500.0, (npts, NVM))

    return {
        # rank-1 per-cell forcings
        "litterhum_daily": litterhum_daily,
        "t2m_daily": t2m_daily,
        "t2m_min_daily": t2m_min_daily,
        "precip_annual": precip_annual,
        "gdd0": gdd0,
        "avail_tree": avail_tree,
        "avail_grass": avail_grass,
        # rank-3 lignin
        "lignin_struc": lignin_struc,
        # last-year memory + boundary
        "lm_lastyearmax": lm_lastyearmax,
        "Tmin_spring_time": Tmin_spring_time,
        "turnover_longterm": turnover_longterm,
        "regenerate": regenerate,
        "herbivores": herbivores,
        # constants / topology (RNG-free)
        "litterpart": np.ones((npts, NVM, NLITT), dtype=np.float64),
        "need_adjacent": np.zeros((npts, NVM), dtype=bool),
        "neighbours": _neighbours_fortran_1based(npts, NBNEIGHB),
        "resolution": np.full((npts, 2), 1.0e5, dtype=np.float64),
        "maxfpc_lastyear": np.zeros((npts, NVM), dtype=np.float64),
        "fpc_max": np.full((npts, NVM), 0.8, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Framework shim
# ---------------------------------------------------------------------------

def run(seed: int, npts: int, treat_expansion: bool = True) -> dict[str, Any]:
    """Framework shim: produces the entry-state artifact under one key.

    Returns ``{"entry_state": dict_of_ndarrays}``. Both jax_route and
    oracle internally call ``draw_entry_state(...)`` directly rather
    than going through this dict round-trip.
    """
    entry = draw_entry_state(
        seed=seed, npts=npts, treat_expansion=treat_expansion,
    )
    return {"entry_state": _entry_state_to_dict(entry)}
