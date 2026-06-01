"""Deterministic seeded input-distribution sampler for ORCHIDEE `prescribe`.

Vendored from the contract-stress-test round-001 exploring-distributions
sampler (see resources/explorations/contract-stress-test/.../prescribe/sampler.py
on the `main` branch). Imports are local to this package. The framework `run`
shim at the bottom adapts the original `sample(n_samples, spatial_extent,
seed=...)` API to the atom callable contract: `run(seed, npts, mode_index) ->
dict`.

Operator-target
---------------
`SUBROUTINE prescribe` @ `src_stomate/stomate_prescribe.f90:90-346`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`
(+ lifecycle helper `prescribe_clear` @ `:52-54`).

The sampler populates the operator's INTENT(in)/INTENT(inout) port surface and
also carries the registry-staged PFT closure tables (`natural`, `is_tree`,
`pheno_code`, `maxdia`, `bm_sapl`) and the mode flags `(ok_dgvm,
lpj_gap_const_mort, restart_none)` that ride the Variant-3 ASCII-stdin wire.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent + registry_staged.

- `cell_iid`                  : per-cell iid uniform draws for value-channel
                                ports.
- `pft_partition_coherent`    : per-cell `veget_cov_max` row is a partition
                                (`SUM_j veget_cov_max(i,j) <= 1`) with the
                                PFT-0 (bare-soil) slot carrying the residual.
- `registry_staged`           : per-PFT closure tables (natural, is_tree,
                                pheno_code, maxdia, bm_sapl) and the mode
                                flags ride the wire as closure metadata; not
                                drawn as INTENT ports.

Mode binding
------------
Three swept boolean flags `(ok_dgvm, lpj_gap_const_mort, restart_none)`
rotated through the four `_MODES` rows (the closed-G arm rotation):

| `mode_index` | arm_name              | `ok_dgvm` | `lpj_gap_const_mort` | `restart_none` |
|:-:|:-:|:-:|:-:|:-:|
| 0 | arm_static_init       | 0 | 1 | 1 |
| 1 | arm_static_norestart  | 0 | 1 | 0 |
| 2 | arm_dgvm_init         | 1 | 1 | 1 |
| 3 | arm_dgvm_norestart    | 1 | 0 | 0 |

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the sampler
with the same `(seed, npts, mode_index)` reproduces byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# nvm = 13 is the canonical 13-PFT pft.def deployment.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — pft_parameters_var.f90 default; deployment count
_NPARTS = 8        # biomass-pool partition — constantes_var.f90:161
_NELEMENTS = 1     # element count — constantes_var.f90:185
_NLEAFAGES = 4     # leaf-age classes — constantes_var.f90:150

# 0-indexed compartment slots (Fortran 1-based in constantes_var.f90).
_ILEAF = 0         # constantes_var.f90:153 ileaf=1
_ICARBRES = 7      # constantes_var.f90:160 icarbres=8
_ICARBON = 0       # constantes_var.f90:186 icarbon=1

# Spatial-extent axis sweep set (informational only — npts is a free axis at
# the Execution layer; the original sweep ran across these four values).
_NPTS_SWEEP = (1, 4, 16, 64)

# Mode-flag rotation — the closed-G arm rotation.
# Each row pins (arm_name, ok_dgvm, lpj_gap_const_mort, restart_none).
_MODES = (
    ("arm_static_init",      0, 1, 1),
    ("arm_static_norestart", 0, 1, 0),
    ("arm_dgvm_init",        1, 1, 1),
    ("arm_dgvm_norestart",   1, 0, 0),
)

# Canonical ORCHIDEE 13-PFT roster — registry-staged closure values.
# Source: pft_parameters_var.f90 / constantes_mtc.f90 (ORCHIDEE 2.0 defaults).
# PFT index 0 (Fortran j=1) is bare soil, never entered by `DO j=2,nvm`.
# pheno_code: 0 <=> pheno_model=='none' ; 1 <=> seasonal ('humgdd' etc.)
_PFT_NATURAL = np.array(
    [False, True, True, True, True, True, True, True, True, True, True, True, True],
    dtype=np.bool_,
)
_PFT_IS_TREE = np.array(
    [False, True, True, True, True, True, True, True, True, False, False, False, False],
    dtype=np.bool_,
)
_PFT_PHENO_CODE = np.array(
    [0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1], dtype=np.int32,
)
_PFT_MAXDIA = np.array(
    [1.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float64,
)


def _stage_bm_sapl() -> np.ndarray:
    """Canonical `bm_sapl(nvm, nparts, nelements)` sapling-biomass registry.

    Source: pft_parameters_var.f90:683 — an ALLOCATABLE SAVE array populated at
    model init from the MTC tables. Held as a registry-staged closure value
    (per round-001 sampler); small non-negative per-compartment values so the
    first-call prescription branch (:283, :315) writes source-default-scale
    biomass. Not an INTENT port — staged on the wire payload.
    """
    bm = np.zeros((_NVM, _NPARTS, _NELEMENTS), dtype=np.float64)
    tree = np.array([0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.02, 0.20],
                    dtype=np.float64).reshape(_NPARTS, _NELEMENTS)
    grass = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.02, 0.30],
                     dtype=np.float64).reshape(_NPARTS, _NELEMENTS)
    for j in range(_NVM):
        if j == 0:
            continue
        bm[j] = tree if _PFT_IS_TREE[j] else grass
    return bm


_BM_SAPL = _stage_bm_sapl()


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `prescribe`.

    `npts` is the horizontal land-domain cell count (free axis at the Execution
    layer). The physical-semantic counts `nvm/nparts/nelements/nleafages` are
    fixed module constants and carried here only for distributor convenience.
    """

    npts: int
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
    """Populated `prescribe` port surface — one draw.

    Keyed by port name. Each field is a `PortValue` (data + metadata). Mode-flag
    scalars and the `SpatialExtent` carrier are scalar metadata, not part of the
    on-wire payload-port tensor surface. The per-PFT closure tables and the
    mode flags ride `closure` as registry-staged metadata.
    """

    # INTENT(in) ports (probe READ order)
    veget_cov_max: PortValue
    dt: PortValue
    # INTENT(inout) ports (probe READ order)
    PFTpresent: PortValue
    everywhere: PortValue
    when_growthinit: PortValue
    biomass: PortValue
    leaf_frac: PortValue
    ind: PortValue
    cn_ind: PortValue
    co2_to_bm: PortValue
    # mode-flag scalar metadata (header) + extent carrier
    arm_name: str
    ok_dgvm: int
    lpj_gap_const_mort: int
    restart_none: int
    _extent: SpatialExtent
    # registry-staged closure tables (Variant-3 wire closure section)
    closure: dict[str, Any] = field(default_factory=dict)

    # Probe READ order for the ascii-stdin distributor (payload section).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "veget_cov_max", "PFTpresent", "everywhere", "when_growthinit",
        "biomass", "leaf_frac", "ind", "cn_ind", "co2_to_bm",
    )


# ---------------------------------------------------------------------------
# Per-port draw helpers — every bound is source-derived (round-001 sampler.py).
# ---------------------------------------------------------------------------
def _draw_veget_cov_max(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`veget_cov_max(npts, nvm)` — per-cell PFT-coverage partition.

    Source: stomate_prescribe.f90:99 declares veget_cov_max as a coverage
    fraction (`unitless;0-1`). Per-cell row is a partition (Dirichlet draw so
    `SUM_j veget_cov_max(i,j) <= 1`). PFT-0 (bare soil) carries the residual;
    ~20% of cells left fully unvegetated to exercise the
    `veget_cov_max(i,j) <= zero` branch at :148 / :226.
    """
    veget = np.zeros((npts, _NVM), dtype=np.float64)
    unveg = rng.random(npts) < 0.20            # ~20% cells fully unvegetated
    for i in range(npts):
        if unveg[i]:
            continue
        bare = rng.uniform(0.0, 0.5)           # bare-soil residual fraction
        alpha = np.ones(_NVM - 1, dtype=np.float64)
        frac = rng.dirichlet(alpha) * (1.0 - bare)
        # zero out a random PFT subset (regional vegetation restriction),
        # rescale so the per-cell partition sum stays <= 1.
        keep = rng.random(_NVM - 1) < 0.55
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


def _draw_biomass(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`biomass(npts, nvm, nparts, nelements)` — per-(part) carbon pools.

    Source: stomate_prescribe.f90:108 `biomass (gC/(m^2 ground))` -> physically
    non-negative. ~35% of (cell, PFT) slots forced near zero so the
    `SUM(biomass) <= min_stomate` first-call prescription branch (:280, :313)
    fires — source-derived branch coverage.
    """
    bm = rng.uniform(0.0, 10.0, size=(npts, _NVM, _NPARTS, _NELEMENTS))
    init_mask = rng.random((npts, _NVM)) < 0.35
    bm[init_mask] = 1.0e-12                     # below min_stomate=1e-8
    return bm.astype(np.float64)


def _draw_leaf_frac(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`leaf_frac(npts, nvm, nleafages)` — leaf-age-class fractions.

    Per-(cell,PFT) Dirichlet over the nleafages axis so each row is a valid
    fraction-partition in [0,1].
    """
    return (
        rng.dirichlet(np.ones(_NLEAFAGES, dtype=np.float64), size=npts * _NVM)
        .reshape(npts, _NVM, _NLEAFAGES)
        .astype(np.float64)
    )


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `prescribe` port surface.

    `draw_index` selects the `_MODES` row (mode-arm rotation modulo 4).
    """
    npts = ext.npts
    arm_name, ok_dgvm, lpj_gap_const_mort, restart_none = _MODES[draw_index % len(_MODES)]

    # --- INTENT(in) ports ----------------------------------------------------
    # dt: time step (dt_days). Source :100 read at :304, :324 as a divisor
    # (must be > 0). Envelope [1, 60] days (closed-G corpus convention).
    dt_val = float(rng.uniform(1.0, 60.0))
    veget = _draw_veget_cov_max(rng, npts)

    # --- INTENT(inout) ports -------------------------------------------------
    # PFTpresent: LOGICAL (0 or 1). Body sets it TRUE where veget>min_stomate.
    pftpresent = rng.random((npts, _NVM)) < 0.5
    # everywhere: REAL [0,1]-bounded indicator. Body sets un.
    everywhere = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)
    # when_growthinit: days since growing-season start. Body sets large_value.
    when_growthinit = rng.uniform(0.0, 1.0e6, size=(npts, _NVM)).astype(np.float64)
    biomass = _draw_biomass(rng, npts)
    leaf_frac = _draw_leaf_frac(rng, npts)
    # ind: density of individuals 1/m^2; [0, 1000] envelope.
    ind = rng.uniform(0.0, 1000.0, size=(npts, _NVM)).astype(np.float64)
    # cn_ind: crown area per individual m^2; [0, 1000] envelope.
    cn_ind = rng.uniform(0.0, 1000.0, size=(npts, _NVM)).astype(np.float64)
    # co2_to_bm: co2 taken up gC m^-2 d^-1; [0, 100] envelope.
    co2_to_bm = rng.uniform(0.0, 100.0, size=(npts, _NVM)).astype(np.float64)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        veget_cov_max=pv(veget, ("npts", "nvm"), "1"),
        dt=pv(np.asarray(dt_val, dtype=np.float64), (), "d"),
        PFTpresent=pv(pftpresent, ("npts", "nvm"), None),
        everywhere=pv(everywhere, ("npts", "nvm"), "1"),
        when_growthinit=pv(when_growthinit, ("npts", "nvm"), "d"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        leaf_frac=pv(leaf_frac, ("npts", "nvm", "nleafages"), "1"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        co2_to_bm=pv(co2_to_bm, ("npts", "nvm"), "gC m-2 d-1"),
        arm_name=arm_name,
        ok_dgvm=ok_dgvm,
        lpj_gap_const_mort=lpj_gap_const_mort,
        restart_none=restart_none,
        _extent=ext,
        closure={
            "ok_dgvm": bool(ok_dgvm),
            "lpj_gap_const_mort": bool(lpj_gap_const_mort),
            "restart_none": bool(restart_none),
            "pft_natural": _PFT_NATURAL,
            "pft_is_tree": _PFT_IS_TREE,
            "pft_pheno_code": _PFT_PHENO_CODE,
            "pft_maxdia": _PFT_MAXDIA,
            "pft_bm_sapl": _BM_SAPL,
        },
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from `(seed, npts, mode_index)`.

    `mode_index` selects which of the four `_MODES` rows binds the trio
    `(ok_dgvm, lpj_gap_const_mort, restart_none)`. The same `(seed, npts,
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
    out["lpj_gap_const_mort"] = np.int32(inp.lpj_gap_const_mort)
    out["restart_none"] = np.int32(inp.restart_none)
    out["arm_name"] = np.array(inp.arm_name, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    # registry-staged PFT closure tables (flat ndarray columns)
    out["pft_natural"] = inp.closure["pft_natural"]
    out["pft_is_tree"] = inp.closure["pft_is_tree"]
    out["pft_pheno_code"] = inp.closure["pft_pheno_code"]
    out["pft_maxdia"] = inp.closure["pft_maxdia"]
    out["pft_bm_sapl"] = inp.closure["pft_bm_sapl"]
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with `outputs = {"draw": {"format": "npz"}}`.
    Sibling atoms (`jax_op`, `oracle`) call `draw_inputs(...)` directly rather
    than going through this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
