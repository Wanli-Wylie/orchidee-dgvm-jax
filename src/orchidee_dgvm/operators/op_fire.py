"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `fire`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../fire/jax_op.py on the
`main` branch). The numerical body is unchanged; the framework `run` shim
at the bottom is the only addition. `OUTPUT_PORTS` is lifted here from the
original `alignment_run.py` so the port list lives next to the op rather
than in a harness.

Operator-target
---------------
`SUBROUTINE fire` @ `src_stomate/lpj_fire.f90:120-519`
@ ORCHIDEE source-of-record, anyearth monorepo HEAD
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: D2 ∘ D1 ∘ A5 ∘ F1
- D2 : scalar mode-flag dispatch (`disable_fire`, `spinup_analytic`,
       `ok_dgvm`, `lpj_gap_const_mort`) — static keyword args, Python `if`
       and `lax.cond`.
- D1 : per-PFT / per-cell predicates (`natural`, `is_tree`, mask divides).
- A5 : per-PFT columnwise arithmetic, broadcast over the `nvm` axis (the
       source `DO j=2,nvm` loop has no cross-PFT dependency).
- F1 : per-part reduction (the `co2_fire` sum over the `nparts` axis).

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM = 13`.
- `nlitt`,`nlevs`,`nparts`,`nelements`,`nbpools` : preserved-as-source
                visible signature axes (read from `.shape`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from orchidee_dgvm.samplers.sampler_fire import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — 1 INTENT(out) + 8 INTENT(inout) ports, in the
# round-002 probe's stdout-emission order. Vendored from the original
# `alignment_run.py` `OUTPUT_PORTS` constant so the port list lives next to
# the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "co2_fire", "fireindex", "firelitter", "biomass", "ind",
    "litter", "dead_leaves", "bm_to_litter", "MatrixA",
)


# ===========================================================================
# Closures — module-scope numeric closure the fire body reads from sibling
# ORCHIDEE modules (constantes_var.f90 / constantes_mtc.f90 / time.f90).
# Values lifted from the ORCHIDEE source-of-record at the pinned commit.
# ===========================================================================
class Closures:
    """Lowered module-scope closure for `fire` (compile-time bake)."""

    # --- pinned physical-semantic shape axis ---
    NVM: ClassVar[int] = 13                       # pft_parameters_var.f90:37

    # --- physical / threshold scalars ---
    MIN_STOMATE: ClassVar[float] = 1.0e-8         # constantes_var.f90:130
    PI: ClassVar[float] = 3.141592653589793238    # constantes_var.f90:216
    ZERO_CELSIUS: ClassVar[float] = 273.15        # constantes_var.f90:236
    TAU_FIRE: ClassVar[float] = 30.0              # constantes_var.f90:703
    LITTER_CRIT: ClassVar[float] = 200.0          # constantes_var.f90:705
    FIRE_RESIST_STRUCT: ClassVar[float] = 0.5     # constantes_var.f90:709
    ONE_YEAR: ClassVar[float] = 365.0             # time.f90:77

    # --- source-pinned PFT / part tables (13-PFT identity pft_to_mtc) ---
    LEAF_TAB: ClassVar[tuple[int, ...]] = (4, 1, 1, 2, 1, 1, 2, 1, 2, 3, 3, 3, 3)
    NATURAL: ClassVar[tuple[bool, ...]] = (
        True, True, True, True, True, True,
        True, True, True, True, True, False, False,
    )
    # flam — constantes_mtc.f90:474-476 ∘ identity. PFT 0 carries the undef
    # sentinel (constantes_var.f90:125) — inert (DO j=2,nvm never reads PFT 0).
    FLAM: ClassVar[tuple[float, ...]] = (
        -9999.0, 0.15, 0.25, 0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25, 0.35, 0.35,
    )
    # resist — constantes_mtc.f90:478-480 ∘ identity. SOURCE-OF-RECORD table
    # (NOT the non-source legacy `(0,.95,.90,.12,...)` deployment table).
    RESIST: ClassVar[tuple[float, ...]] = (
        -9999.0, 0.95, 0.90, 0.90, 0.90, 0.90, 0.90,
        0.90, 0.90, 0.0, 0.0, 0.0, 0.0,
    )
    # co2frac(nparts) — constantes_var.f90:713-714.
    CO2FRAC: ClassVar[tuple[float, ...]] = (
        0.95, 0.95, 0.0, 0.3, 0.0, 0.0, 0.95, 0.95,
    )
    # firefrac_coeff(4) — constantes_var.f90:721. Thonicke (2001) eq.9 coeffs.
    FIREFRAC_COEFF: ClassVar[tuple[float, ...]] = (0.45, 0.8, 0.6, 0.13)

    # --- index-base constants (Fortran 1-based -> JAX 0-based) ---
    # nparts compartment indices, constantes_var.f90:153-160.
    ILEAF: ClassVar[int] = 0          # ileaf       = 1
    IROOT: ClassVar[int] = 5          # iroot       = 6
    ICARBRES: ClassVar[int] = 7       # icarbres    = 8
    # nlevs litter-level indices, constantes_var.f90:169-170.
    IABOVE: ClassVar[int] = 0         # iabove      = 1
    IBELOW: ClassVar[int] = 1         # ibelow      = 2
    # nlitt litter-pool indices, constantes_var.f90:174-175.
    IMETABOLIC: ClassVar[int] = 0     # imetabolic  = 1
    ISTRUCTURAL: ClassVar[int] = 1    # istructural = 2
    # nelements index, constantes_var.f90:186.
    ICARBON: ClassVar[int] = 0        # icarbon     = 1
    # nbpools MatrixA indices, constantes_var.f90:190-192.
    ISTRUCTURAL_ABOVE: ClassVar[int] = 0   # istructural_above = 1
    IMETABOLIC_ABOVE: ClassVar[int] = 2    # imetabolic_above  = 3


# ===========================================================================
# Typed I/O — Inputs / Outputs frozen dataclasses, registered as JAX pytrees.
# INTENT(inout) ports carry an `_in` suffix on the input side so the same
# source port name reappears un-suffixed on `Outputs`.
# ===========================================================================
@dataclass(frozen=True)
class Inputs:
    """`fire` input port surface — source INTENT(in)/INTENT(inout) ports.

    All field arrays carry `jnp.float64` leaves. `veget_cov_max` (source
    INTENT(in), lpj_fire.f90:146) is body-inactive and dropped.
    """

    # scalar physical parameter
    dt: jax.Array
    # INTENT(in) field-array ports
    litterpart: jax.Array
    litterhum_daily: jax.Array
    t2m_daily: jax.Array
    lignin_struc: jax.Array
    # INTENT(inout) ports — incoming state
    fireindex_in: jax.Array
    firelitter_in: jax.Array
    biomass_in: jax.Array
    ind_in: jax.Array
    litter_in: jax.Array
    dead_leaves_in: jax.Array
    bm_to_litter_in: jax.Array
    MatrixA_in: jax.Array


@dataclass(frozen=True)
class Outputs:
    """`fire` output port surface — 1 INTENT(out) + 8 INTENT(inout) ports."""

    co2_fire: jax.Array
    fireindex: jax.Array
    firelitter: jax.Array
    biomass: jax.Array
    ind: jax.Array
    litter: jax.Array
    dead_leaves: jax.Array
    bm_to_litter: jax.Array
    MatrixA: jax.Array


jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[
        "dt",
        "litterpart",
        "litterhum_daily",
        "t2m_daily",
        "lignin_struc",
        "fireindex_in",
        "firelitter_in",
        "biomass_in",
        "ind_in",
        "litter_in",
        "dead_leaves_in",
        "bm_to_litter_in",
        "MatrixA_in",
    ],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=[
        "co2_fire",
        "fireindex",
        "firelitter",
        "biomass",
        "ind",
        "litter",
        "dead_leaves",
        "bm_to_litter",
        "MatrixA",
    ],
    meta_fields=[],
)


# ===========================================================================
# Helper — FUNCTION firefrac_func  (lpj_fire.f90:542-579)
# ===========================================================================
def _firefrac_func(x: jax.Array) -> jax.Array:
    """Annual fire fraction from the long-term fire index.

    Source: ``FUNCTION firefrac_func`` at lpj_fire.f90:542-579 — Thonicke et
    al. (2001) eq. 9 with ORCHIDEE-tuned coefficients.
    """
    coeff = jnp.asarray(Closures.FIREFRAC_COEFF, dtype=x.dtype)
    xm1 = x - 1.0
    denom = (
        -coeff[3] * xm1 * xm1 * xm1
        + coeff[2] * xm1 * xm1
        + coeff[1] * xm1
        + coeff[0]
    )
    return x * jnp.exp(xm1 / denom)


# ===========================================================================
# Main operator — source-faithful translation of lpj_fire.f90:120-519.
# Mode flags are static keywords — Python `if` / `lax.cond` selects the
# structurally distinct sub-computations.
# ===========================================================================
def fire(
    inputs: Inputs,
    *,
    probe_id: str = "",
    disable_fire_i: int = 0,
    spinup_analytic_i: int = 0,
    ok_dgvm_i: int = 0,
    lpj_gap_const_mort_i: int = 0,
) -> Outputs:
    """Re-implement ORCHIDEE SUBROUTINE fire."""
    del probe_id  # trace label only — not consumed by the numerical body

    # ----- unpack source-INTENT fields ----------------------------------------
    litterpart = inputs.litterpart
    litterhum_daily = inputs.litterhum_daily
    t2m_daily = inputs.t2m_daily
    lignin_struc = inputs.lignin_struc

    fireindex = inputs.fireindex_in
    firelitter = inputs.firelitter_in
    biomass = inputs.biomass_in
    ind = inputs.ind_in
    litter = inputs.litter_in
    dead_leaves = inputs.dead_leaves_in
    bm_to_litter = inputs.bm_to_litter_in
    MatrixA = inputs.MatrixA_in

    fireindex_in = fireindex
    firelitter_in = firelitter

    dtype = fireindex.dtype
    npts, nvm = fireindex.shape
    dt = jnp.asarray(inputs.dt, dtype=dtype)

    C = Closures
    natural = jnp.asarray(C.NATURAL, dtype=bool)
    leaf_tab = jnp.asarray(C.LEAF_TAB)
    is_tree = leaf_tab <= 2
    flam = jnp.asarray(C.FLAM, dtype=dtype)
    resist = jnp.asarray(C.RESIST, dtype=dtype)
    co2frac = jnp.asarray(C.CO2FRAC, dtype=dtype)
    pft_active = jnp.arange(nvm) >= 1

    # ----- §1.4 Initialize output (lpj_fire.f90:246-249) --------------------
    co2_fire = jnp.zeros((npts, nvm), dtype=dtype)

    # ======================================================================
    # §2 Determine fire probability   (lpj_fire.f90:257-299)
    # ======================================================================
    litter_metab_above = litter[:, C.IMETABOLIC, :, C.IABOVE, C.ICARBON]
    litter_struct_above = litter[:, C.ISTRUCTURAL, :, C.IABOVE, C.ICARBON]
    litter_above = litter_metab_above + litter_struct_above

    moist_cond = (t2m_daily[:, None] > C.ZERO_CELSIUS) & (
        litter_above > C.MIN_STOMATE)
    moist_numer = (
        litterpart[:, :, C.IMETABOLIC] * litter_metab_above
        + litterpart[:, :, C.ISTRUCTURAL] * litter_struct_above
    )
    moist_raw = (
        moist_numer / jnp.where(moist_cond, litter_above, 1.0)
    ) * flam[None, :]
    moistlimit = jnp.where(moist_cond, moist_raw, 0.0)

    fire_cond = moistlimit > C.MIN_STOMATE
    x = jnp.where(
        fire_cond,
        litterhum_daily[:, None] / jnp.where(fire_cond, moistlimit, 1.0),
        0.0,
    )
    fireindex_daily = jnp.where(fire_cond, jnp.exp(-C.PI * x * x), 0.0)

    fireindex = (
        (C.TAU_FIRE - dt) * fireindex + dt * fireindex_daily
    ) / C.TAU_FIRE
    firelitter = (
        (C.TAU_FIRE - dt) * firelitter + dt * litter_above
    ) / C.TAU_FIRE
    fireindex = jnp.where(pft_active[None, :], fireindex, fireindex_in)
    firelitter = jnp.where(pft_active[None, :], firelitter, firelitter_in)

    # ======================================================================
    # §3 Fire fraction   (lpj_fire.f90:301-335)
    # ======================================================================
    aff = _firefrac_func(fireindex)

    aff_gt = aff > 0.1
    pow_base = jnp.where(aff_gt, 1.0 - aff, 1.0)
    daily_fire = jnp.where(
        aff_gt,
        1.0 - pow_base ** (dt / C.ONE_YEAR),
        aff * dt / C.ONE_YEAR,
    )
    firefrac = jnp.where(natural[None, :], daily_fire, 0.0)
    firefrac = jnp.where(firelitter < C.LITTER_CRIT, 0.0, firefrac)
    firefrac = jnp.maximum(0.001 * dt / C.ONE_YEAR, firefrac)
    firefrac = jnp.where(natural[None, :], firefrac, 0.0)
    firefrac = jnp.where(pft_active[None, :], firefrac, 0.0)

    # (:332) IF (disable_fire) firefrac = zero — whole-array scalar gate.
    disable_flag = jnp.asarray(disable_fire_i) != 0
    firefrac = lax.cond(
        disable_flag,
        lambda f: jnp.zeros_like(f),
        lambda f: f,
        firefrac,
    )

    # ======================================================================
    # §4 Fire impact   (lpj_fire.f90:337-423)
    # ======================================================================
    leaf_biomass = biomass[:, :, C.ILEAF, C.ICARBON]
    fire_disturb_base = (1.0 - resist[None, :]) * firefrac
    fire_disturb = jnp.where(
        is_tree[None, :] | (leaf_biomass > C.MIN_STOMATE),
        fire_disturb_base,
        0.0,
    )

    k_idx = jnp.arange(biomass.shape[2])
    is_root_or_res = (k_idx == C.IROOT) | (k_idx == C.ICARBRES)
    grass = ~is_tree
    burn_mask = ~(
        grass[None, :, None] & is_root_or_res[None, None, :]
    )
    burn_mask = jnp.broadcast_to(burn_mask, (npts, nvm, biomass.shape[2]))

    burn_mask4 = burn_mask[:, :, :, None]
    fire_disturb4 = fire_disturb[:, :, None, None]

    co2_terms = biomass * fire_disturb4 * co2frac[None, None, :, None] / dt
    co2_fire = co2_fire + jnp.sum(
        jnp.where(burn_mask4, co2_terms, 0.0), axis=(2, 3)
    )

    residue_bm = biomass * fire_disturb4 * (1.0 - co2frac[None, None, :, None])
    elem_is_carbon = jnp.arange(biomass.shape[3]) == C.ICARBON
    bm_residue_add = jnp.where(
        burn_mask4 & elem_is_carbon[None, None, None, :], residue_bm, 0.0
    )
    bm_to_litter = bm_to_litter + bm_residue_add

    biomass = jnp.where(
        burn_mask4, (1.0 - fire_disturb4) * biomass, biomass
    )

    density_gate = (jnp.asarray(ok_dgvm_i) != 0) | (
        jnp.asarray(lpj_gap_const_mort_i) == 0
    )
    ind = jnp.where(
        density_gate & is_tree[None, :],
        (1.0 - fire_disturb) * ind,
        ind,
    )

    # ======================================================================
    # §5 Burn litter   (lpj_fire.f90:425-502)
    # ======================================================================
    co2_fire = co2_fire + litter_metab_above * firefrac / dt

    metab_factor = jnp.where(
        pft_active[None, :, None], (1.0 - firefrac)[:, :, None], 1.0
    )
    litter = litter.at[:, C.IMETABOLIC, :, C.IABOVE, :].multiply(
        metab_factor
    )

    struc_residual = C.FIRE_RESIST_STRUCT * lignin_struc[:, :, C.IABOVE]

    co2_fire = co2_fire + (
        litter_struct_above * firefrac * (1.0 - struc_residual) / dt
    )

    struct_residue = litter_struct_above * firefrac * struc_residual
    new_struct_above = (
        litter_struct_above * (1.0 - firefrac) + struct_residue
    )
    litter = litter.at[:, C.ISTRUCTURAL, :, C.IABOVE, C.ICARBON].set(
        jnp.where(pft_active, new_struct_above, litter_struct_above)
    )

    co2_fire = jnp.where(pft_active[None, :], co2_fire, 0.0)

    firefrac_pft = jnp.where(pft_active[None, :], firefrac, 0.0)
    struc_res_pft = jnp.where(pft_active[None, :], struc_residual, 0.0)

    def _spinup_update(m):
        m = m.at[:, :, C.ISTRUCTURAL_ABOVE, C.ISTRUCTURAL_ABOVE].add(
            -firefrac_pft + firefrac_pft * struc_res_pft
        )
        m = m.at[:, :, C.IMETABOLIC_ABOVE, C.IMETABOLIC_ABOVE].add(
            -firefrac_pft
        )
        return m

    spinup_flag = jnp.asarray(spinup_analytic_i) != 0
    MatrixA = lax.cond(spinup_flag, _spinup_update, lambda m: m, MatrixA)

    dead_factor = jnp.where(
        pft_active[None, :, None], (1.0 - firefrac)[:, :, None], 1.0
    )
    dead_leaves = dead_leaves * dead_factor

    return Outputs(
        co2_fire=co2_fire,
        fireindex=fireindex,
        firelitter=firelitter,
        biomass=biomass,
        ind=ind,
        litter=litter,
        dead_leaves=dead_leaves,
        bm_to_litter=bm_to_litter,
        MatrixA=MatrixA,
    )


# --- JIT wrapper — static_argnames covers the trace token + the 4 mode flags;
#     the flags genuinely change graph structure → static. ---
JITTED_OP = jax.jit(
    fire,
    static_argnames=(
        "probe_id",
        "disable_fire_i",
        "spinup_analytic_i",
        "ok_dgvm_i",
        "lpj_gap_const_mort_i",
    ),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is float64 across the board (all wire ports are REAL(r_std)).
    """
    f64 = jnp.float64

    def f(name):
        return jnp.asarray(getattr(draw, name).data, dtype=f64)

    return Inputs(
        dt=jnp.asarray(float(draw.dt.data), dtype=f64),
        litterpart=f("litterpart"),
        litterhum_daily=f("litterhum_daily"),
        t2m_daily=f("t2m_daily"),
        lignin_struc=f("lignin_struc"),
        fireindex_in=f("fireindex"),
        firelitter_in=f("firelitter"),
        biomass_in=f("biomass"),
        ind_in=f("ind"),
        litter_in=f("litter"),
        dead_leaves_in=f("dead_leaves"),
        bm_to_litter_in=f("bm_to_litter"),
        MatrixA_in=f("MatrixA"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs
# the JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        disable_fire_i=int(draw.disable_fire_i),
        spinup_analytic_i=int(draw.spinup_analytic_i),
        ok_dgvm_i=int(draw.ok_dgvm_i),
        lpj_gap_const_mort_i=int(draw.lpj_gap_const_mort_i),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
