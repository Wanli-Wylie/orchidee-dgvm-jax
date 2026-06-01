"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `gap`.

Vendored from the round-005 DGVM-chain JAX composer's `_gap_full_state` leaf
function (see resources/explorations/v1-archived/K-operator-composition/
rounds/round-005/outputs/composition/jax_composer.py lines 901-1029 on the
`main` branch). The numerical body is unchanged; the chain-state plumbing is
replaced with a standalone `Inputs`/`Outputs` pair matching the gap probe's
port surface, and a framework `run` shim adapts to the atom callable contract.

Operator-target
---------------
`SUBROUTINE gap` extracted from round-005 chain probe at
probe_chain.F90:582-694 (mirrors ORCHIDEE source-of-record
`src_stomate/lpj_gap.f90:117-341`).

Pattern composition: gap = D2 ∘ A5 ∘ B3
- D2 : scalar mode-flag dispatch (`ok_dgvm`, `lpj_gap_const_mort`) — encoded as
       static keyword arguments + Python `if`. Two flags = four modes.
- A5 : per-PFT columnwise-independent arithmetic, static-unrolled over NVM.
- B3 : cell-iid arithmetic over the npts cell axis (whole-array WHERE blocks).

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM=13`.
- `nparts`    : pinned — `Closures.NPARTS=8`.
- `nelements` : pinned — `Closures.NELEMENTS=1`.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_gap import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the INTENT(out) `mortality` + the 3 INTENT(inout)
# ports re-emitted (probe stdout order).
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "mortality",
    "biomass",
    "ind",
    "bm_to_litter",
)

# Per-port rank for shape reconstruction (oracle uses this).
_PORT_RANK: dict[str, int] = {
    "mortality": 2,
    "biomass": 4,
    "ind": 2,
    "bm_to_litter": 4,
}


# =============================================================================
# §1  Closures classvar — module-scope numeric closure the gap body reads from
#     sibling Fortran modules, lowered into compile-time class attributes.
#     Values lifted verbatim from round-005 probe_chain.F90 module preamble
#     (Section A/B/C: lines 49-209).
# =============================================================================
class Closures:
    """Lowered module-scope closure for `gap`."""

    # ---- physical-semantic shape-axis extents (pinned) ----
    NVM: ClassVar[int] = 13          # probe_chain.F90:52
    NPARTS: ClassVar[int] = 8        # probe_chain.F90:53
    NELEMENTS: ClassVar[int] = 1     # probe_chain.F90:54

    # ---- biomass-compartment index-base constants (0-based JAX; Fortran 1-based)
    ILEAF: ClassVar[int] = 0         # Fortran ileaf = 1
    ISAPABOVE: ClassVar[int] = 1     # Fortran isapabove = 2
    ISAPBELOW: ClassVar[int] = 2     # Fortran isapbelow = 3
    IHEARTABOVE: ClassVar[int] = 3   # Fortran iheartabove = 4
    IHEARTBELOW: ClassVar[int] = 4   # Fortran iheartbelow = 5
    IROOT: ClassVar[int] = 5         # Fortran iroot = 6
    IFRUIT: ClassVar[int] = 6        # Fortran ifruit = 7
    ICARBRES: ClassVar[int] = 7      # Fortran icarbres = 8
    ICARBON: ClassVar[int] = 0       # Fortran icarbon = 1

    # ---- numeric / threshold constants (probe_chain.F90:94-116) ----
    ZERO: ClassVar[float] = 0.0
    UN: ClassVar[float] = 1.0
    UNDEF: ClassVar[float] = -9999.0
    ZERO_CELSIUS: ClassVar[float] = 273.15
    MIN_STOMATE: ClassVar[float] = 1.0e-8
    REF_GREFF: ClassVar[float] = 0.035
    MIN_AVAIL: ClassVar[float] = 0.01
    NPP_LONGTERM_INIT: ClassVar[float] = 10.0
    SPRING_DAYS_MAX: ClassVar[float] = 40.0
    FROST_DAMAGE_LIMIT: ClassVar[float] = -3.0 + 273.15
    COLDNESS_MORT: ClassVar[float] = 0.04
    ONE_YEAR: ClassVar[float] = 365.0

    # ---- PFT-table arrays (length NVM=13; probe_chain.F90:157-191) ----
    IS_TREE: ClassVar[tuple[bool, ...]] = (
        False, True, True, True, True, True, True,
        True, True, False, False, False, False,
    )
    SLA: ClassVar[tuple[float, ...]] = (
        1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3, 2.6e-2,
        1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2,
    )
    LEAF_TAB: ClassVar[tuple[int, ...]] = (4, 1, 1, 2, 1, 1, 2, 1, 2, 3, 3, 3, 3)
    PHENO_TYPE: ClassVar[tuple[int, ...]] = (0, 1, 3, 1, 1, 2, 1, 2, 2, 4, 4, 2, 3)
    RESIDENCE_TIME: ClassVar[tuple[float, ...]] = (
        -9999.0, 30., 30., 40., 40., 40., 80., 80., 80., 0., 0., 0., 0.,
    )
    TMIN_CRIT: ClassVar[tuple[float, ...]] = (
        -9999.0, 273.15, 273.15,
        -30. + 273.15, -14. + 273.15, -30. + 273.15,
        -45. + 273.15, -45. + 273.15,
        -9999.0, -9999.0, -9999.0, -9999.0, -9999.0,
    )
    AVAILABILITY_FACT: ClassVar[tuple[float, ...]] = (
        -9999.0, 0.14, 0.14, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05,
        -9999.0, -9999.0, -9999.0, -9999.0,
    )


# =============================================================================
# §2  Typed pytree I/O — Inputs / Outputs frozen dataclasses, registered as
#     JAX pytrees.
# =============================================================================
@dataclasses.dataclass(frozen=True)
class Inputs:
    """`gap` input port surface."""

    # --- scalar header ---
    dt: jax.Array                    # () f64

    # --- INTENT(in) ports ---
    npp_longterm: jax.Array          # (npts, nvm) f64
    turnover_longterm: jax.Array     # (npts, nvm, nparts, nelements) f64
    lm_lastyearmax: jax.Array        # (npts, nvm) f64
    PFTpresent: jax.Array            # (npts, nvm) bool
    t2m_min_daily: jax.Array         # (npts,) f64
    Tmin_spring_time: jax.Array      # (npts, nvm) f64

    # --- INTENT(inout) ports ---
    biomass: jax.Array               # (npts, nvm, nparts, nelements) f64
    ind: jax.Array                   # (npts, nvm) f64
    bm_to_litter: jax.Array          # (npts, nvm, nparts, nelements) f64


@dataclasses.dataclass(frozen=True)
class Outputs:
    """`gap` output port surface."""

    mortality: jax.Array             # (npts, nvm) f64           — INTENT(out)
    biomass: jax.Array               # (npts, nvm, nparts, nelements) f64
    ind: jax.Array                   # (npts, nvm) f64
    bm_to_litter: jax.Array          # (npts, nvm, nparts, nelements) f64


_INPUT_FIELDS = [f.name for f in dataclasses.fields(Inputs)]
_OUTPUT_FIELDS = [f.name for f in dataclasses.fields(Outputs)]

jax.tree_util.register_dataclass(
    Inputs, data_fields=_INPUT_FIELDS, meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs, data_fields=_OUTPUT_FIELDS, meta_fields=[],
)


# =============================================================================
# §3  Helper — replica of jax_composer.py `_safe_div`.
# =============================================================================
def _safe_div(x: jax.Array) -> jax.Array:
    """Return `x` where |x|>0 else 1 — guards `a / x` against zero division."""
    return jnp.where(jnp.abs(x) > 0.0, x, 1.0)


# =============================================================================
# §4  The operator body. Vendored from jax_composer.py:_gap_full_state with
#     the chain-state plumbing replaced by the standalone Inputs/Outputs pair.
# =============================================================================
def gap(inputs: Inputs, *, probe_id: str = "",
        ok_dgvm_i: int = 1, lpj_gap_const_mort_i: int = 0) -> Outputs:
    """JAX re-implementation of SUBROUTINE gap."""
    del probe_id  # trace-only; not consumed by the numeric body

    C = Closures
    ok_dgvm = bool(ok_dgvm_i)
    lpj_gap_const_mort = bool(lpj_gap_const_mort_i)

    # --- lift Closures tables to traced arrays (compile-time-folded) ----
    sla = jnp.asarray(C.SLA, dtype=jnp.float64)
    residence_time = jnp.asarray(C.RESIDENCE_TIME, dtype=jnp.float64)
    tmin_crit = jnp.asarray(C.TMIN_CRIT, dtype=jnp.float64)
    availability_fact = jnp.asarray(C.AVAILABILITY_FACT, dtype=jnp.float64)
    is_tree_py = np.asarray(C.IS_TREE, dtype=bool)
    leaf_tab_py = np.asarray(C.LEAF_TAB, dtype=np.int32)
    pheno_type_py = np.asarray(C.PHENO_TYPE, dtype=np.int32)
    tmin_crit_py = np.asarray(C.TMIN_CRIT, dtype=np.float64)

    # --- working copies of every INTENT(inout) port + traced inputs ---
    dt = inputs.dt
    npp_longterm = inputs.npp_longterm
    turnover_longterm = inputs.turnover_longterm
    lm_lastyearmax = inputs.lm_lastyearmax
    PFTpresent = inputs.PFTpresent.astype(bool)
    t2m_min_daily = inputs.t2m_min_daily
    Tmin_spring_time = inputs.Tmin_spring_time
    biomass = inputs.biomass
    ind = inputs.ind
    bm_to_litter = inputs.bm_to_litter

    nvm = C.NVM
    mortality = jnp.zeros_like(ind)
    one_year = C.ONE_YEAR

    # =====================================================================
    # §4.1  DO j = 2, nvm  (Fortran 1-based; Python 0-based starts at 1).
    # =====================================================================
    for j in range(1, nvm):
        if is_tree_py[j]:
            # ---- tree branch ----
            if not lpj_gap_const_mort:
                lm_pos = PFTpresent[:, j] & (lm_lastyearmax[:, j] > C.MIN_STOMATE)
                turnover_sum = (
                    turnover_longterm[:, j, C.ILEAF, C.ICARBON]
                    + turnover_longterm[:, j, C.IROOT, C.ICARBON]
                    + turnover_longterm[:, j, C.IFRUIT, C.ICARBON]
                    + turnover_longterm[:, j, C.ISAPABOVE, C.ICARBON]
                    + turnover_longterm[:, j, C.ISAPBELOW, C.ICARBON]
                )
                delta_biomass = jnp.maximum(
                    npp_longterm[:, j] - turnover_sum, 0.0
                )
                vigour = jnp.where(
                    lm_pos,
                    delta_biomass / _safe_div(lm_lastyearmax[:, j] * sla[j]),
                    0.0,
                )
                availability = availability_fact[j] / (1.0 + C.REF_GREFF * vigour)
                mort = jnp.where(
                    PFTpresent[:, j],
                    jnp.maximum(C.MIN_AVAIL, availability) * dt / one_year,
                    mortality[:, j],
                )
                mortality = mortality.at[:, j].set(mort)
            else:
                mort = jnp.where(
                    PFTpresent[:, j],
                    dt / (residence_time[j] * one_year),
                    mortality[:, j],
                )
                mortality = mortality.at[:, j].set(mort)

            if ok_dgvm:
                full_kill = PFTpresent[:, j] & (npp_longterm[:, j] <= C.MIN_STOMATE)
                mortality = mortality.at[:, j].set(
                    jnp.where(full_kill, 1.0, mortality[:, j])
                )

            if ok_dgvm and (float(tmin_crit_py[j]) != C.UNDEF):
                cold_cond = t2m_min_daily < tmin_crit[j]
                mortality = mortality.at[:, j].set(
                    jnp.where(
                        cold_cond,
                        jnp.minimum(
                            1.0,
                            C.COLDNESS_MORT * (tmin_crit[j] - t2m_min_daily)
                            + mortality[:, j],
                        ),
                        mortality[:, j],
                    )
                )

            if ok_dgvm and int(leaf_tab_py[j]) == 1 and int(pheno_type_py[j]) == 2:
                spring_active = (
                    (Tmin_spring_time[:, j] > 0.0)
                    & (Tmin_spring_time[:, j] < C.SPRING_DAYS_MAX + 1.0)
                )
                cold_active = t2m_min_daily < C.FROST_DAMAGE_LIMIT
                spring_mort = jnp.minimum(
                    1.0,
                    0.01 * (C.FROST_DAMAGE_LIMIT - t2m_min_daily)
                    * Tmin_spring_time[:, j] / C.SPRING_DAYS_MAX
                    + mortality[:, j],
                )
                mortality = mortality.at[:, j].set(
                    jnp.where(spring_active & cold_active,
                              spring_mort, mortality[:, j])
                )

            # update biomass + bm_to_litter
            mort_4d = mortality[:, j, None, None]
            dmort = mort_4d * biomass[:, j, :, :]
            present_4d = PFTpresent[:, j, None, None]
            bm_to_litter = bm_to_litter.at[:, j, :, :].set(
                jnp.where(
                    present_4d,
                    bm_to_litter[:, j, :, :] + dmort,
                    bm_to_litter[:, j, :, :],
                )
            )
            biomass = biomass.at[:, j, :, :].set(
                jnp.where(
                    present_4d,
                    biomass[:, j, :, :] - dmort,
                    biomass[:, j, :, :],
                )
            )
            if ok_dgvm:
                ind = ind.at[:, j].set(
                    jnp.where(
                        PFTpresent[:, j],
                        ind[:, j] * (1.0 - mortality[:, j]),
                        ind[:, j],
                    )
                )
        else:
            # ---- grass branch (fires only in non-DGVM, non-const-mort) ----
            if (not ok_dgvm) and (not lpj_gap_const_mort):
                full_kill = (
                    PFTpresent[:, j]
                    & (npp_longterm[:, j] <= C.NPP_LONGTERM_INIT)
                )
                mortality = mortality.at[:, j].set(
                    jnp.where(full_kill, 1.0, mortality[:, j])
                )
                mort_4d = mortality[:, j, None, None]
                dmort = mort_4d * biomass[:, j, :, :]
                present_4d = PFTpresent[:, j, None, None]
                bm_to_litter = bm_to_litter.at[:, j, :, :].set(
                    jnp.where(
                        present_4d,
                        bm_to_litter[:, j, :, :] + dmort,
                        bm_to_litter[:, j, :, :],
                    )
                )
                biomass = biomass.at[:, j, :, :].set(
                    jnp.where(
                        present_4d,
                        biomass[:, j, :, :] - dmort,
                        biomass[:, j, :, :],
                    )
                )

    mortality = mortality / dt

    return Outputs(
        mortality=mortality,
        biomass=biomass,
        ind=ind,
        bm_to_litter=bm_to_litter,
    )


# --- JIT wrapper — static_argnames covers the trace-only probe_id + the two
#     mode flags. The mode flags genuinely change graph structure (Python `if`
#     selects the active sub-blocks) so they must be static. ---
JITTED_OP = jax.jit(
    gap,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""
    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        npp_longterm=f64("npp_longterm"),
        turnover_longterm=f64("turnover_longterm"),
        lm_lastyearmax=f64("lm_lastyearmax"),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=jnp.bool_),
        t2m_min_daily=f64("t2m_min_daily"),
        Tmin_spring_time=f64("Tmin_spring_time"),
        biomass=f64("biomass"),
        ind=f64("ind"),
        bm_to_litter=f64("bm_to_litter"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs the
# JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        ok_dgvm_i=int(draw.ok_dgvm),
        lpj_gap_const_mort_i=int(draw.lpj_gap_const_mort),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
