"""Deterministic seeded input-distribution sampler for ORCHIDEE `light`.

Extracted from the K round-005 DGVM-chain composer materials on `main`
(see `resources/explorations/v1-archived/K-operator-composition/rounds/
round-005/outputs/composition/`). The composer never carried a standalone
`light` sampler — this file is authored fresh for the standalone atomic-
equivalence harness, mirroring the shape of the sibling `prescribe`
sampler (ascii-stdin wire) and using `numpy.random.default_rng(seed)`
PCG64 determinism.

Operator-target
---------------
`SUBROUTINE light` @ `src_stomate/lpj_light.f90:198-572`
@ ORCHIDEE monorepo commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18`.
Re-extracted into the probe verbatim from `probe_chain.F90:700-899` of
the K round-005 monolithic chain probe.

The sampler populates the operator's INTENT(in)/INTENT(inout) port
surface and carries the registry-staged PFT closure tables
(`natural`, `is_tree`, `sla`, `ext_coeff`) on the wire payload.

Sampler-category declaration
----------------------------
    cell_iid + pft_partition_coherent + registry_staged.

- `cell_iid`               : per-cell iid uniform draws for value-channel
                              ports.
- `pft_partition_coherent` : per-cell `veget_cov_max` row is a partition
                              (`SUM_j veget_cov_max(i,j) <= 1`) so the
                              §2.1 fracnat = 1 - SUM(agri veget_cov_max)
                              stays in [0, 1]. PFT-0 (bare-soil) slot
                              carries the residual.
- `registry_staged`        : per-PFT closure tables (`natural`,
                              `is_tree`, `sla`, `ext_coeff`) ride the
                              wire as closure metadata; not drawn as
                              INTENT ports.

Data protocol
-------------
The sampler emits pure numpy ndarrays. Each port value carries
`data`/`dims`/`units` metadata in a `PortValue`. Wire-format encoding
(ASCII-stdin Variant-3) is the separate distributor's job
(`distributor_ascii_stdin.py`); the sampler is wire-format-agnostic.

Mode binding
------------
`light` has exactly one mode-relevant flag — `ok_dgvm`. The Fortran body
takes a true two-arm dispatch on it (`lpj_light.f90:340` IF (ok_dgvm)
THEN ... ELSE ... ENDIF). Both arms are exercised, giving 2 modes:

| `mode_index` | probe_id      | `ok_dgvm` |
|:-:|:-:|:-:|
| 0 | `light.dgvm`  | 1 |
| 1 | `light.static`| 0 |

Determinism: `numpy.random.default_rng(seed)` (PCG64). Re-invoking the
sampler with the same `(seed, npts, mode_index)` reproduces
byte-identical ndarrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Physical-semantic axis counts — held fixed (per-axis record).
# nvm = 13 is the canonical 13-PFT pft.def deployment.
# ---------------------------------------------------------------------------
_NVM = 13          # PFT count — pft_parameters_var.f90:37 default
_NPARTS = 8        # biomass compartments — constantes_var.f90:161
_NELEMENTS = 1     # element count — constantes_var.f90:185

# 0-indexed compartment slots (Fortran 1-based in constantes_var.f90).
_IBARE_SECHIBA = 0  # constantes_var.f90:141 ibare_sechiba = 1

# Mode-flag rotation. Light has a single arity-2 mode flag `ok_dgvm`.
# Row layout: (probe_id, ok_dgvm).
_MODES = (
    ("light.dgvm",   1),
    ("light.static", 0),
)

# Canonical ORCHIDEE 13-PFT tables — registry-staged closure values.
# Source: pft_parameters_var.f90 / constantes_mtc.f90 (ORCHIDEE 2.0 defaults).
# PFT index 0 (Fortran j=1) is bare soil, never entered by `DO j=2,nvm`.
_PFT_NATURAL = np.array(
    [True, True, True, True, True, True, True, True, True,
     True, True, False, False],
    dtype=np.bool_,
)
_PFT_IS_TREE = np.array(
    [False, True, True, True, True, True, True, True, True,
     False, False, False, False],
    dtype=np.bool_,
)
# sla and ext_coeff are the per-PFT tables light reads via the
# `veget_lastlight` recomputation block (lpj_light.f90:485-520).
_PFT_SLA = np.array(
    [1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3, 2.6e-2,
     1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2],
    dtype=np.float64,
)
_PFT_EXT_COEFF = np.full((_NVM,), 0.5, dtype=np.float64)


@dataclass(frozen=True)
class SpatialExtent:
    """Runtime discretization extents for `light`.

    `npts` is the horizontal land-domain cell count (free axis at the
    Execution layer). The physical-semantic counts
    `nvm/nparts/nelements` are fixed module constants and carried here
    only for distributor convenience.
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
    """Populated `light` port surface — one draw.

    Field set = 7 INTENT(in) array ports + 1 INTENT(in) scalar (`dt`)
    + 5 INTENT(inout) array ports + mode-flag scalar metadata + extent
    + registry-staged closure tables.
    """

    # --- scalar header port ---
    dt: PortValue
    # --- INTENT(in) array ports (probe READ order) ---
    veget_cov_max: PortValue   # (npts, nvm)
    fpc_max: PortValue         # (npts, nvm)
    PFTpresent: PortValue      # (npts, nvm)  bool
    cn_ind: PortValue          # (npts, nvm)
    lai: PortValue             # (npts, nvm)
    maxfpc_lastyear: PortValue # (npts, nvm)
    lm_lastyearmax: PortValue  # (npts, nvm)
    # --- INTENT(inout) array ports (probe READ order) ---
    ind: PortValue             # (npts, nvm)
    biomass: PortValue         # (npts, nvm, nparts, nelements)
    veget_lastlight: PortValue # (npts, nvm)
    bm_to_litter: PortValue    # (npts, nvm, nparts, nelements)
    mortality: PortValue       # (npts, nvm) — declared INTENT(inout), body never writes
    # --- mode-flag scalar metadata + extent carrier ---
    probe_id: str
    ok_dgvm: int
    _extent: SpatialExtent
    # --- registry-staged closure tables (Variant-3 wire closure section) ---
    closure: dict[str, Any] = field(default_factory=dict)

    # Probe READ order for the ASCII distributor (payload section).
    PAYLOAD_PORT_ORDER: ClassVar[tuple[str, ...]] = (
        "veget_cov_max", "fpc_max", "PFTpresent",
        "cn_ind", "lai", "maxfpc_lastyear", "lm_lastyearmax",
        "ind", "biomass", "veget_lastlight", "bm_to_litter", "mortality",
    )


# ---------------------------------------------------------------------------
# Per-port draw helpers — source-derived bounds. Light reads its INTENT(in)
# ports as coverage / index / extinction-friendly fractions; the §2.1
# fracnat = 1 - SUM(agri veget_cov_max) must stay in [0, 1].
# ---------------------------------------------------------------------------


def _draw_veget_cov_max(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`veget_cov_max(npts, nvm)` — per-cell PFT-coverage partition.

    Per-cell row is a partition (Dirichlet draw scaled by a within-cell
    natural fraction <= 1 - bare). Bare-soil PFT-0 carries the residual,
    so `fracnat = 1 - SUM_{agri} veget_cov_max` is in [0, 1].
    """
    veget = np.zeros((npts, _NVM), dtype=np.float64)
    for i in range(npts):
        bare = float(rng.uniform(0.0, 0.4))
        alpha = np.ones(_NVM - 1, dtype=np.float64)
        frac = rng.dirichlet(alpha) * (1.0 - bare)
        keep = rng.random(_NVM - 1) < 0.55
        if keep.any():
            frac = np.where(keep, frac, 0.0)
            s = frac.sum()
            if s > 0.0:
                frac = frac * (1.0 - bare) / s
        else:
            frac = np.zeros(_NVM - 1, dtype=np.float64)
        veget[i, _IBARE_SECHIBA] = bare
        veget[i, 1:] = frac
    return veget


def _draw_biomass(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`biomass(npts, nvm, nparts, nelements)` — per-(part) carbon pools.

    Non-negative; the body multiplies by `survive(j) <= 1` (lpj_light.f90:434).
    """
    return rng.uniform(0.0, 10.0, size=(npts, _NVM, _NPARTS, _NELEMENTS)).astype(
        np.float64
    )


def _draw_bm_to_litter(rng: np.random.Generator, npts: int) -> np.ndarray:
    """`bm_to_litter` — accumulator port; body adds `biomass * (1 - survive)`."""
    return rng.uniform(0.0, 5.0, size=(npts, _NVM, _NPARTS, _NELEMENTS)).astype(
        np.float64
    )


def _draw_one(rng: np.random.Generator, ext: SpatialExtent, draw_index: int) -> Inputs:
    """One deterministic draw — a populated `light` port surface.

    `draw_index` selects the `_MODES` row (modulo 2). The `(seed, npts,
    mode_index)` triple is exposed via `draw_inputs(...)`.
    """
    npts = ext.npts
    probe_id, ok_dgvm = _MODES[draw_index % len(_MODES)]

    # --- INTENT(in) scalar port ---
    # dt: time step (dt_days). Body uses dt at :433 (`light_death/dt`) and at
    # :573 (`light_death = light_death/dt`). Envelope [1, 60] days
    # (closed-G corpus convention; matches prescribe).
    dt_val = float(rng.uniform(1.0, 60.0))

    # --- INTENT(in) array ports ---
    veget = _draw_veget_cov_max(rng, npts)
    # fpc_max: per-PFT FPC ceiling [0, 1].
    fpc_max = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)
    # PFTpresent: LOGICAL.
    pftpresent = rng.random((npts, _NVM)) < 0.6
    # cn_ind: crown area per individual m^2; [0, 5] envelope so per-cell
    # sumfpc routinely exceeds fpc_crit=0.95 (so the dense-canopy branch fires).
    cn_ind = rng.uniform(0.0, 5.0, size=(npts, _NVM)).astype(np.float64)
    # lai: leaf area index; occasionally val_exp=999999 (lpj_light.f90:487/505).
    lai = rng.uniform(0.0, 8.0, size=(npts, _NVM)).astype(np.float64)
    lai_val_exp_mask = rng.random((npts, _NVM)) < 0.10
    lai[lai_val_exp_mask] = 999999.0
    # maxfpc_lastyear: per-PFT FPC ceiling from prior year [0, 1].
    maxfpc_lastyear = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)
    # lm_lastyearmax: maximum yearly leaf mass; [0, 200] gC m^-2.
    lm_lastyearmax = rng.uniform(0.0, 200.0, size=(npts, _NVM)).astype(np.float64)

    # --- INTENT(inout) array ports ---
    # ind: density of individuals m^-2; [0, 1] envelope. Source body
    # produces fpc_nat = cn_ind * ind / fracnat (lpj_light.f90:312); we keep
    # ind in a range where `sumfpc` can exceed fpc_crit per cell.
    ind = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)
    biomass = _draw_biomass(rng, npts)
    # veget_lastlight: prior `light` output; non-negative.
    veget_lastlight = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)
    bm_to_litter = _draw_bm_to_litter(rng, npts)
    # mortality: declared INTENT(inout); body never writes. Sample anyway.
    mortality = rng.uniform(0.0, 1.0, size=(npts, _NVM)).astype(np.float64)

    def pv(data: np.ndarray, dims: tuple[str, ...], units: str | None) -> PortValue:
        return PortValue(data=data, dims=dims, units=units)

    return Inputs(
        dt=pv(np.asarray(dt_val, dtype=np.float64), (), "d"),
        veget_cov_max=pv(veget, ("npts", "nvm"), "1"),
        fpc_max=pv(fpc_max, ("npts", "nvm"), "1"),
        PFTpresent=pv(pftpresent, ("npts", "nvm"), None),
        cn_ind=pv(cn_ind, ("npts", "nvm"), "m2"),
        lai=pv(lai, ("npts", "nvm"), "1"),
        maxfpc_lastyear=pv(maxfpc_lastyear, ("npts", "nvm"), "1"),
        lm_lastyearmax=pv(lm_lastyearmax, ("npts", "nvm"), "gC m-2"),
        ind=pv(ind, ("npts", "nvm"), "m-2"),
        biomass=pv(biomass, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        veget_lastlight=pv(veget_lastlight, ("npts", "nvm"), "1"),
        bm_to_litter=pv(bm_to_litter, ("npts", "nvm", "nparts", "nelements"), "gC m-2"),
        mortality=pv(mortality, ("npts", "nvm"), "d-1"),
        probe_id=probe_id,
        ok_dgvm=ok_dgvm,
        _extent=ext,
        closure={
            "ok_dgvm": bool(ok_dgvm),
            "pft_natural": _PFT_NATURAL,
            "pft_is_tree": _PFT_IS_TREE,
            "pft_sla": _PFT_SLA,
            "pft_ext_coeff": _PFT_EXT_COEFF,
        },
    )


# ---------------------------------------------------------------------------
# Framework shim — exposes `draw_inputs` (returns a typed `Inputs`) for sibling
# atoms (jax_op, oracle) to call internally, and `run(...)` as the atom
# callable that lands the draw as a dict-of-ndarrays artifact.
# ---------------------------------------------------------------------------


def draw_inputs(seed: int, npts: int, mode_index: int) -> Inputs:
    """Construct one typed `Inputs` deterministically from
    `(seed, npts, mode_index)`.

    `mode_index` selects which of the two `_MODES` rows binds `ok_dgvm`.
    The same `(seed, npts, mode_index)` triple always yields the same
    `Inputs` (PCG64 determinism).
    """
    rng = np.random.default_rng(int(seed))
    ext = SpatialExtent(npts=int(npts))
    return _draw_one(rng, ext, int(mode_index))


def _inputs_to_dict(inp: Inputs) -> dict[str, Any]:
    """Flatten an `Inputs` pytree into a plain dict of ndarrays + scalars.

    Lands cleanly as an `npz` artifact. Scalars are kept as 0-d arrays for
    npz packability.
    """
    out: dict[str, Any] = {}
    for port_name in Inputs.PAYLOAD_PORT_ORDER:
        out[port_name] = getattr(inp, port_name).data
    out["dt"] = inp.dt.data
    # mode-flag header
    out["ok_dgvm"] = np.int32(inp.ok_dgvm)
    out["probe_id"] = np.array(inp.probe_id, dtype=np.str_)
    out["npts"] = np.int32(inp._extent.npts)
    out["nvm"] = np.int32(inp._extent.nvm)
    out["nparts"] = np.int32(inp._extent.nparts)
    out["nelements"] = np.int32(inp._extent.nelements)
    # registry-staged PFT closure tables
    out["pft_natural"] = inp.closure["pft_natural"]
    out["pft_is_tree"] = inp.closure["pft_is_tree"]
    out["pft_sla"] = inp.closure["pft_sla"]
    out["pft_ext_coeff"] = inp.closure["pft_ext_coeff"]
    return out


def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: emit one draw as a single `draw` artifact (npz dict).

    Declared on the matching Atom JSON with
    `outputs = {"draw": {"format": "npz"}}`. Sibling atoms (`jax_op`,
    `oracle`) call `draw_inputs(...)` directly rather than going through
    this dict round-trip.
    """
    inp = draw_inputs(seed=seed, npts=npts, mode_index=mode_index)
    return {"draw": _inputs_to_dict(inp)}
