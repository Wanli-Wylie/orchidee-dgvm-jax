"""Deterministic seeded input-distribution sampler for ORCHIDEE `gap`.

The `gap` SUBROUTINE was extracted from the round-005 DGVM chain composition
(resources/explorations/v1-archived/K-operator-composition/rounds/round-005/
outputs/composition/probe_chain.F90:582-694). Unlike the contract-stress-test
atoms (`kill`, `establish`, `prescribe`), gap has no pre-existing standalone
sampler on `main`; this sampler is authored fresh for the standalone-equivalence
atom, with input distributions chosen from the body's own thresholds and the
ORCHIDEE physical-semantic envelopes the other DGVM-block samplers use.

Operator-target
---------------
`SUBROUTINE gap` extracted from round-005 chain probe (mirrors
`src_stomate/lpj_gap.f90:117-341` of the ORCHIDEE source-of-record).
Body-of-record: 113 LoC at probe_chain.F90:582-694.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent

- `cell_iid`               : per-(cell, PFT, ...) iid uniform draws over
                             physically reasonable envelopes.
- `pft_partition_coherent` : PFTpresent biased high so natural-PFT slots
                             (j>=1, the loop `DO j=2,nvm` excludes bare j=0)
                             fire non-trivially across both tree and grass
                             branches.

Mode binding
------------
Two swept boolean flags `(ok_dgvm, lpj_gap_const_mort)` rotated through four
`_MODES` rows, mirroring the kill atom's witness pattern:

| `mode_index` | `probe_id` | `ok_dgvm` | `lpj_gap_const_mort` | semantic                  |
|:-:|:-:|:-:|:-:|:-:|
| 0 | gap.p01    | 1 | 0 | DGVM, growth-efficiency mortality (default DGVM) |
| 1 | gap.p02    | 1 | 1 | DGVM, constant residence-time mortality          |
| 2 | gap.p03    | 0 | 0 | non-DGVM, growth-efficiency (grass branch live)  |
| 3 | gap.p04    | 0 | 1 | non-DGVM, constant mortality (grass branch off)  |

Mode rationale:
* `ok_dgvm` toggles tree-branch DGVM-only sub-blocks (npp-kill, cold-mort,
  spring-frost, ind decay) AND the grass branch ON (only fires when
  `.NOT. ok_dgvm .AND. .NOT. lpj_gap_const_mort`).
* `lpj_gap_const_mort` toggles tree-branch mortality formula
  (growth-efficiency vs `dt / (residence_time*one_year)`).

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record). Mirrors the
# round-005 chain probe (probe_chain.F90:52-60) and the kill/establish atoms.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — standard 13-PFT pft.def deployment
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # biomass elements (carbon only) — constantes_var.f90:185

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the execution declares its own sweep).
_NPTS_SWEEP = (1, 8, 32)

# Mode-flag rotation — the closed-G `_MODES` witness pattern.
# Each row pins (probe_id, ok_dgvm, lpj_gap_const_mort).
_MODES: tuple[tuple[str, int, int], ...] = (
    ("gap.p01", 1, 0),  # ok_dgvm_T__gap_F  — default DGVM growth-efficiency
    ("gap.p02", 1, 1),  # ok_dgvm_T__gap_T  — DGVM with const-mort
    ("gap.p03", 0, 0),  # ok_dgvm_F__gap_F  — non-DGVM (grass branch fires)
    ("gap.p04", 0, 1),  # ok_dgvm_F__gap_T  — non-DGVM with const-mort
)

# ---------------------------------------------------------------------------
# Per-port admissible-input bounds.
# Choices keyed to the gap body:
#  - npp_longterm: gC/m2/yr. Includes range straddling min_stomate (kill
#    branch) and npp_longterm_init=10 (grass-kill threshold).
#  - turnover_longterm: gC/m2/yr per part. Kept smaller than npp_longterm so
#    delta_biomass = npp_longterm - sum(turnover) stays positive in most cells.
#  - lm_lastyearmax: gC/m2. Includes some near-zero to test the
#    `lm_lastyearmax > min_stomate` guard.
#  - t2m_min_daily: Kelvin. Range straddles the tmin_crit array values
#    (~243..273 K) and frost_damage_limit (~270 K) so the cold-mort and
#    spring-frost branches fire.
#  - Tmin_spring_time: days. Range covers 0..50 (spring_days_max=40 threshold).
#  - biomass: gC/m2. Per-tree-PFT positive draws; non-tree slots get small.
#  - ind: individuals/m2.
#  - bm_to_litter: gC/m2/day. Non-negative.
# ---------------------------------------------------------------------------
_BOUNDS_REAL: dict[str, tuple[float, float]] = {
    "npp_longterm":      (-5.0,  300.0),
    "turnover_longterm": (0.0,   30.0),
    "lm_lastyearmax":    (0.0,   200.0),
    "t2m_min_daily":     (230.0, 285.0),
    "Tmin_spring_time":  (0.0,   50.0),
    "biomass":           (0.0,   200.0),
    "ind":               (0.0,   1.0),
    "bm_to_litter":      (0.0,   50.0),
}

# Probability that PFTpresent is True per (cell, PFT) — biased high so the
# tree and grass branches both fire on natural PFTs (j>=1).
_PROB_PFTPRESENT: float = 0.85


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime + physical-semantic extents for `gap`.

    `npts` is the horizontal land-domain cell count (free axis at the Execution
    layer). nvm / nparts / nelements are pinned to the round-005 deployment.
    """

    npts: int
    nvm: int = _NVM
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
    """Populated `gap` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of the
    on-wire payload-port tensor surface.
    """

    # scalar header port (sweep at the Execution layer if desired)
    dt: PortValue
    # INTENT(in) payload ports (probe READ order)
    npp_longterm: PortValue
    turnover_longterm: PortValue
    lm_lastyearmax: PortValue
    PFTpresent: PortValue
    t2m_min_daily: PortValue
    Tmin_spring_time: PortValue
    # INTENT(inout) payload ports (probe READ order)
    biomass: PortValue
    ind: PortValue
    bm_to_litter: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    probe_id: str
    ok_dgvm: int
    lpj_gap_const_mort: int
    _extent: SpatialExtent

    # Probe READ order for the ascii-stdin distributor (matches probe_gap.F90).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "npp_longterm",
        "turnover_longterm",
        "lm_lastyearmax",
        "PFTpresent",
        "t2m_min_daily",
        "Tmin_spring_time",
        "biomass",
        "ind",
        "bm_to_litter",
    )


def _draw_real(
    rng: np.random.Generator, name: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Per-element iid uniform draw over the bounds-table envelope."""
    lo, hi = _BOUNDS_REAL[name]
    return rng.uniform(lo, hi, size=shape).astype(np.float64)


def _draw_one(
    rng: np.random.Generator, ext: SpatialExtent, draw_index: int
) -> Inputs:
    """One deterministic draw — a populated `gap` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    nvm = ext.nvm
    nparts = ext.nparts
    nelements = ext.nelements

    probe_id, ok_dgvm, lpj_gap_const_mort = _MODES[draw_index % len(_MODES)]

    s1 = (npts,)
    s2 = (npts, nvm)
    s4 = (npts, nvm, nparts, nelements)

    # ---- REAL value-channel ports — cell_iid uniform draws ----
    npp_longterm = _draw_real(rng, "npp_longterm", s2)
    turnover_longterm = _draw_real(rng, "turnover_longterm", s4)
    lm_lastyearmax = _draw_real(rng, "lm_lastyearmax", s2)
    t2m_min_daily = _draw_real(rng, "t2m_min_daily", s1)
    Tmin_spring_time = _draw_real(rng, "Tmin_spring_time", s2)
    biomass = _draw_real(rng, "biomass", s4)
    ind = _draw_real(rng, "ind", s2)
    bm_to_litter = _draw_real(rng, "bm_to_litter", s4)

    # ---- LOGICAL port — Bernoulli draw biased high ----
    PFTpresent = rng.random(s2) < _PROB_PFTPRESENT

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(1.0, dtype=np.float64), (), "d"),
        npp_longterm=pv(npp_longterm, ("npts", "nvm"), "gC m-2 yr-1"),
        turnover_longterm=pv(turnover_longterm, ("npts", "nvm", "nparts", "nelements"), "gC m-2 yr-1"),
        lm_lastyearmax=pv(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        PFTpresent=pv(PFTpresent, ("npts", "nvm"), None),
        t2m_min_daily=pv(t2m_min_daily, ("npts",), "K"),
        Tmin_spring_time=pv(Tmin_spring_time, ("npts", "nvm"), "d"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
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

    Lands cleanly as an `npz` artifact. Scalars are kept as 0-d arrays for
    npz packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    out["dt"] = inp.dt.data
    # mode-flag header
    out["ok_dgvm"] = np.int32(inp.ok_dgvm)
    out["lpj_gap_const_mort"] = np.int32(inp.lpj_gap_const_mort)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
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
