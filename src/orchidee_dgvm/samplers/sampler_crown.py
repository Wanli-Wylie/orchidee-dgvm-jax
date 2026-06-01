"""Deterministic seeded input-distribution sampler for ORCHIDEE `crown`.

Operator-target
---------------
`SUBROUTINE crown` @ ORCHIDEE monorepo `src_stomate/lpj_crown.f90`, mirrored
verbatim into the round-005 chain probe at `probe_chain.F90:1325-1363`. The
JAX leaf-function mirror is `_crown_full_state` at
`resources/explorations/v1-archived/K-operator-composition/rounds/round-005/
outputs/composition/jax_composer.py:1187-1216`.

The sampler populates the crown port surface:

  INTENT(in):    PFTpresent (npts,nvm) bool
                 ind         (npts,nvm)
                 biomass     (npts,nvm,nparts,nelements)
                 woodmass_ind(npts,nvm)
  INTENT(inout): veget_cov_max(npts,nvm)  -- body-inactive (declared INOUT
                                             but never written by the body)
                 height       (npts,nvm)
  INTENT(out):   cn_ind       (npts,nvm)  -- initialised inside the body

Sampler-category
----------------
    cell_iid + pft_partition_coherent

- `cell_iid`                 : per-(cell, PFT, ...) iid uniform draws.
- `pft_partition_coherent`   : woodmass / PFT-presence seeded so the
  `WHERE (PFTpresent .AND. woodmass_ind > min_stomate)` mask in the
  tree branch fires non-trivially per natural-tree PFT slot.

Mode binding
------------
Crown has no per-case mode flags. The `_MODES` table here therefore has a
single row (mode_index in {0}). The triple `(seed, npts, mode_index)` is
kept for shim symmetry with sibling atoms (e.g. `kill`).

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the
sampler with the same `(seed, npts, mode_index)` reproduces byte-identical
ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts (pinned to the round-005 chain probe's
# deployment; see jax_composer.py:163-172).
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count
_NPARTS = 8        # biomass compartments
_NELEMENTS = 1     # biomass elements (carbon only)

# Spatial-extent axis sweep set (informational; npts is a free axis at the
# Execution layer).
_NPTS_SWEEP = (1, 4, 16)

# Mode-flag rotation — crown has no real modes; single-row table kept for
# shim symmetry.
_MODES: tuple[tuple[str], ...] = (
    ("crown.p01",),
)

# Per-port admissible-input bounds (source-derived).
# woodmass_ind is the key kill/keep variable for the tree branch — span both
# below and well above the min_stomate threshold so the WHERE mask is
# non-trivial.
_BOUNDS_REAL: dict[str, tuple[float, float]] = {
    "ind":            (0.0, 1.0e2),
    "biomass":        (0.0, 1.0e3),
    "woodmass_ind":   (0.0, 1.0e2),
    "veget_cov_max":  (0.0, 1.0),
    "height":         (0.0, 5.0e1),
}

_PROB_PFTPRESENT: float = 0.85

# Fraction of cells per natural-tree PFT slot driven into the
# "woodmass_ind <= min_stomate" regime (no-pipe branch) so both sides of
# the tree-branch WHERE mask are exercised.
_LOW_WOODMASS_FRACTION_PER_PFT: float = 0.30

# Source PARAMETER lifted as a constant.
_MIN_STOMATE: float = 1.0e-8


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime + physical-semantic extents for `crown`."""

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
    """Populated `crown` port surface — one draw.

    The IN ports plus the body-active INOUT ports (`height`) and the
    body-inactive INOUT carrier (`veget_cov_max`) are all populated. The
    OUT port `cn_ind` is not on the wire (initialised inside the body).
    """

    # INTENT(in) payload ports (4)
    PFTpresent: PortValue
    ind: PortValue
    biomass: PortValue
    woodmass_ind: PortValue
    # INTENT(inout) payload ports (2)
    veget_cov_max: PortValue
    height: PortValue
    # mode-flag scalar metadata + extent carrier
    probe_id: str
    _extent: SpatialExtent

    # Probe READ order for the ascii-stdin distributor.
    # Transcribed from probe_crown.F90 READ ORDER.
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "PFTpresent",
        "ind",
        "biomass",
        "woodmass_ind",
        "veget_cov_max",
        "height",
    )


def _draw_real(
    rng: np.random.Generator, name: str, shape: tuple[int, ...]
) -> np.ndarray:
    """Per-element iid uniform draw over the source-derived envelope."""
    lo, hi = _BOUNDS_REAL[name]
    return rng.uniform(lo, hi, size=shape).astype(np.float64)


def _seed_woodmass_partition(
    rng: np.random.Generator,
    woodmass_ind: np.ndarray,
    PFTpresent: np.ndarray,
) -> None:
    """Structure the tree-branch WHERE mask coverage.

    Crown's tree branch fires only where `PFTpresent .AND. woodmass_ind >
    min_stomate`. To exercise both arms of that mask, drive a per-PFT
    fraction of cells (in natural-tree slots j=1..8) into
    `woodmass_ind <= min_stomate` while keeping the rest in the live regime.
    """
    npts, nvm = woodmass_ind.shape
    n_low = max(1, int(round(_LOW_WOODMASS_FRACTION_PER_PFT * npts)))
    # 0-based; source DO j = 2, nvm. Natural-tree slots are j = 1..8.
    for j in range(1, nvm):
        cells = rng.choice(npts, size=min(n_low, npts), replace=False)
        PFTpresent[cells, j] = True
        woodmass_ind[cells, j] = 0.0  # below min_stomate


def _draw_one(
    rng: np.random.Generator, ext: SpatialExtent, draw_index: int
) -> Inputs:
    """One deterministic draw — a populated `crown` port surface."""
    npts = ext.npts
    nvm = ext.nvm
    nparts = ext.nparts
    nelements = ext.nelements

    (probe_id,) = _MODES[draw_index % len(_MODES)]

    s2 = (npts, nvm)
    s4 = (npts, nvm, nparts, nelements)

    # 5 REAL value-channel ports — cell_iid uniform draws.
    ind = _draw_real(rng, "ind", s2)
    biomass = _draw_real(rng, "biomass", s4)
    woodmass_ind = _draw_real(rng, "woodmass_ind", s2)
    veget_cov_max = _draw_real(rng, "veget_cov_max", s2)
    height = _draw_real(rng, "height", s2)

    # 1 LOGICAL port — Bernoulli draws.
    PFTpresent = rng.random(s2) < _PROB_PFTPRESENT

    # WHERE-mask coverage seeding.
    _seed_woodmass_partition(rng, woodmass_ind, PFTpresent)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        PFTpresent=pv(PFTpresent, ("npts", "nvm"), None),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        woodmass_ind=pv(woodmass_ind, ("npts", "nvm"), "gC m-2"),
        veget_cov_max=pv(veget_cov_max, ("npts", "nvm"), None),
        height=pv(height, ("npts", "nvm"), "m"),
        probe_id=probe_id,
        _extent=ext,
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for
# sibling atoms (jax_op, oracle) to call internally, and `run(...)` as the
# atom callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int = 0) -> Inputs:
    """Construct one typed `Inputs` deterministically from
    `(seed, npts, mode_index)`. Crown has a single mode row; `mode_index`
    is accepted for interface symmetry but only `0` is meaningful.
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + scalars.

    Lands cleanly as an `npz` artifact. Bool ports are cast to float64 for
    on-disk uniformity (per the framework convention).
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        data = getattr(inp, port_name).data
        if data.dtype == np.bool_:
            out[port_name] = data.astype(np.float64)
        else:
            out[port_name] = data
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    out["nparts"] = np.int32(inp._extent.nparts)
    out["nelements"] = np.int32(inp._extent.nelements)
    return out


def run(seed: int, npts: int, mode_index: int = 0) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict)."""
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
