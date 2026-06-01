"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `kill`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../kill/jax_op.py on the
`main` branch). The numerical body is unchanged; the framework `run` shim
at the bottom is the only addition. `OUTPUT_PORTS` is lifted here from the
original `alignment_run.py` so the port list lives next to the op rather than
in a harness.

Operator-target
---------------
`SUBROUTINE kill` @ `src_stomate/lpj_kill.f90:63-262`
@ ORCHIDEE source-of-record, anyearth monorepo HEAD
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Pattern composition: kill = D2 ∘ D1 ∘ A5
- D2 : scalar mode-flag dispatch (`ok_dgvm`, `lpj_gap_const_mort`) — encoded as
       traced `mode_param` keywords + `jnp.where` dispatch.
- D1 : per-cell kill predicates / per-PFT table predicates as boolean masks.
- A5 : the PFT axis `DO j = 2, nvm` is statically unrolled (NVM identity-
       bearing).

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM=13`.
- `nleafages` : pinned — `Closures.NLEAFAGES=4`.
- `nparts`    : pinned — `Closures.NPARTS=8`.
- `nelements` : pinned — `Closures.NELEMENTS=1`.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_kill import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 14 INTENT(inout) ports, in the round-002 probe's
# stdout-emission order. Vendored from the original `alignment_run.py`
# `OUTPUT_PORTS` constant so the port list lives next to the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "senescence", "PFTpresent", "cn_ind", "ind", "RIP_time", "age",
    "when_growthinit", "everywhere", "veget_cov_max", "npp_longterm",
    "leaf_age", "leaf_frac", "biomass", "bm_to_litter",
)

# Per-port rank for shape reconstruction (oracle uses this; kept here so the
# port surface table lives next to the op).
_PORT_RANK: dict[str, int] = {
    "senescence": 2, "PFTpresent": 2, "cn_ind": 2, "ind": 2, "RIP_time": 2,
    "age": 2, "when_growthinit": 2, "everywhere": 2, "veget_cov_max": 2,
    "npp_longterm": 2, "leaf_age": 3, "leaf_frac": 3, "biomass": 4,
    "bm_to_litter": 4,
}

_LOGICAL_PORTS = frozenset({"senescence", "PFTpresent"})


# =============================================================================
# §1  Closures classvar — module-scope numeric closure the kill body reads from
#     sibling Fortran modules, lowered into compile-time class attributes.
# =============================================================================
class Closures:
    """Lowered module-scope closure for `kill`."""

    # ---- physical-semantic shape-axis extents (pinned) ----
    NVM: ClassVar[int] = 13         # pft_parameters_var.f90:37
    NLEAFAGES: ClassVar[int] = 4    # constantes_var.f90:150
    NPARTS: ClassVar[int] = 8       # constantes_var.f90:161
    NELEMENTS: ClassVar[int] = 1    # constantes_var.f90:185

    # ---- biomass-compartment index-base constants (0-based JAX; Fortran 1-based)
    ILEAF: ClassVar[int] = 0        # Fortran ileaf = 1       — constantes_var.f90:153
    ISAPABOVE: ClassVar[int] = 1    # Fortran isapabove = 2   — constantes_var.f90:154
    ISAPBELOW: ClassVar[int] = 2    # Fortran isapbelow = 3   — constantes_var.f90:155
    IHEARTABOVE: ClassVar[int] = 3  # Fortran iheartabove = 4 — constantes_var.f90:156
    IHEARTBELOW: ClassVar[int] = 4  # Fortran iheartbelow = 5 — constantes_var.f90:157
    IROOT: ClassVar[int] = 5        # Fortran iroot = 6       — constantes_var.f90:158
    IFRUIT: ClassVar[int] = 6       # Fortran ifruit = 7      — constantes_var.f90:159
    ICARBRES: ClassVar[int] = 7     # Fortran icarbres = 8    — constantes_var.f90:160
    ICARBON: ClassVar[int] = 0      # Fortran icarbon = 1     — constantes_var.f90:186

    # ---- numeric / threshold constants ----
    MIN_STOMATE: ClassVar[float] = 1.0e-8   # constantes_var.f90:130
    ZERO: ClassVar[float] = 0.0             # constantes_var.f90:218
    LARGE_VALUE: ClassVar[float] = 1.0e33   # constantes_var.f90:131
    NPP_KILL_GRASS: ClassVar[float] = 500.0  # source literal — lpj_kill.f90:157

    # ---- PFT-table arrays (nvm=13 default deployment) ----
    NATURAL: ClassVar[tuple[bool, ...]] = (
        True, True, True, True, True, True, True,
        True, True, True, True, False, False,
    )
    IS_TREE: ClassVar[tuple[bool, ...]] = (
        False, True, True, True, True, True, True,
        True, True, False, False, False, False,
    )


# =============================================================================
# §2  Typed pytree I/O — Inputs / Outputs frozen dataclasses, registered as
#     JAX pytrees.
# =============================================================================
@dataclasses.dataclass(frozen=True)
class Inputs:
    """`kill` input port surface."""

    # --- INTENT(in) active payload (1) ---
    lm_lastyearmax: jax.Array       # (npts, nvm) f64

    # --- INTENT(inout) ports (14) ---
    senescence: jax.Array           # (npts, nvm) bool
    PFTpresent: jax.Array           # (npts, nvm) bool
    cn_ind: jax.Array               # (npts, nvm) f64
    ind: jax.Array                  # (npts, nvm) f64
    RIP_time: jax.Array             # (npts, nvm) f64
    age: jax.Array                  # (npts, nvm) f64
    when_growthinit: jax.Array      # (npts, nvm) f64
    everywhere: jax.Array           # (npts, nvm) f64
    veget_cov_max: jax.Array        # (npts, nvm) f64
    npp_longterm: jax.Array         # (npts, nvm) f64
    leaf_age: jax.Array             # (npts, nvm, nleafages) f64
    leaf_frac: jax.Array            # (npts, nvm, nleafages) f64
    biomass: jax.Array              # (npts, nvm, nparts, nelements) f64
    bm_to_litter: jax.Array         # (npts, nvm, nparts, nelements) f64


@dataclasses.dataclass(frozen=True)
class Outputs:
    """`kill` output port surface — the 14 INTENT(inout) ports re-emitted."""

    senescence: jax.Array
    PFTpresent: jax.Array
    cn_ind: jax.Array
    ind: jax.Array
    RIP_time: jax.Array
    age: jax.Array
    when_growthinit: jax.Array
    everywhere: jax.Array
    veget_cov_max: jax.Array
    npp_longterm: jax.Array
    leaf_age: jax.Array
    leaf_frac: jax.Array
    biomass: jax.Array
    bm_to_litter: jax.Array


_INPUT_FIELDS = [f.name for f in dataclasses.fields(Inputs)]
_OUTPUT_FIELDS = [f.name for f in dataclasses.fields(Outputs)]

jax.tree_util.register_dataclass(
    Inputs, data_fields=_INPUT_FIELDS, meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs, data_fields=_OUTPUT_FIELDS, meta_fields=[],
)


# =============================================================================
# §3  The operator body.
# =============================================================================
def kill(inputs: Inputs, *, probe_id: str = "",
         ok_dgvm_i: int = 1, lpj_gap_const_mort_i: int = 0) -> Outputs:
    """JAX re-implementation of SUBROUTINE kill (lpj_kill.f90:63-262)."""
    del probe_id  # trace-only; not consumed by the numeric body

    # --- mode flags as 0-d boolean arrays ---
    ok_dgvm = jnp.asarray(ok_dgvm_i) != 0
    lpj_gap_const_mort = jnp.asarray(lpj_gap_const_mort_i) != 0

    # --- working copies of every INTENT(inout) port ---
    senescence = inputs.senescence
    PFTpresent = inputs.PFTpresent
    cn_ind = inputs.cn_ind
    ind = inputs.ind
    RIP_time = inputs.RIP_time
    age = inputs.age
    when_growthinit = inputs.when_growthinit
    everywhere = inputs.everywhere
    veget_cov_max = inputs.veget_cov_max
    npp_longterm = inputs.npp_longterm
    leaf_age = inputs.leaf_age
    leaf_frac = inputs.leaf_frac
    biomass = inputs.biomass
    bm_to_litter = inputs.bm_to_litter
    lm_lastyearmax = inputs.lm_lastyearmax

    C = Closures
    ms = C.MIN_STOMATE
    zero = C.ZERO

    # =========================================================================
    # §1  Kill PFTs — DO j = 2, nvm  (lpj_kill.f90:123-258).
    # =========================================================================
    for j in range(1, C.NVM):
        if not C.NATURAL[j]:
            continue
        is_tree_j = C.IS_TREE[j]

        # per-PFT slices (whole-array broadcast over the npts cell axis)
        PFTpresent_j = PFTpresent[:, j]            # (npts,) bool
        ind_j = ind[:, j]                          # (npts,)
        lm_j = lm_lastyearmax[:, j]                # (npts,)
        biomass_j = biomass[:, j, :, :]            # (npts, nparts, nelements)

        # --- 1.1 DGVM kill predicate (:131-137) ---
        killed_dgvm = PFTpresent_j & (
            (ind_j < ms) | (lm_j < ms)
        )

        # --- 1.2.1 static (STOMATE-no-DGVM) kill predicate (:144-147) ---
        bio_icarbres = biomass_j[:, C.ICARBRES, C.ICARBON]
        bio_iroot = biomass_j[:, C.IROOT, C.ICARBON]
        bio_ileaf = biomass_j[:, C.ILEAF, C.ICARBON]
        killed_static = (
            PFTpresent_j
            & (
                (bio_icarbres <= zero)
                | (bio_iroot < -ms)
                | (bio_ileaf < -ms)
            )
            & (ind_j > zero)
        )

        # --- D2 mode dispatch: ok_dgvm selects the kill predicate ---
        was_killed = jnp.where(ok_dgvm, killed_dgvm, killed_static)

        # --- 1.2.2 grass NPP overwrite (:154-160) ---
        if not is_tree_j:
            npp_overwrite = (
                was_killed & (~lpj_gap_const_mort) & (~ok_dgvm)
            )
            npp_longterm = npp_longterm.at[:, j].set(
                jnp.where(npp_overwrite, C.NPP_KILL_GRASS, npp_longterm[:, j])
            )

        # --- 1.3 Bookkeeping for killed PFTs (:167-195) ---
        wk_col = was_killed[:, None, None]                  # (npts,1,1)
        bm_to_litter_j = bm_to_litter[:, j, :, :]           # (npts,nparts,nel)
        bm_to_litter_j = jnp.where(
            wk_col, bm_to_litter_j + biomass_j, bm_to_litter_j
        )
        biomass_j_new = jnp.where(wk_col, zero, biomass_j)
        bm_to_litter = bm_to_litter.at[:, j, :, :].set(bm_to_litter_j)
        biomass = biomass.at[:, j, :, :].set(biomass_j_new)

        # --- 1.4 Update veget_cov_max in DGVM (:199-210) ---
        wk_dgvm = was_killed & ok_dgvm
        PFTpresent = PFTpresent.at[:, j].set(
            jnp.where(wk_dgvm, False, PFTpresent[:, j])
        )
        veget_cov_max = veget_cov_max.at[:, j].set(
            jnp.where(wk_dgvm, zero, veget_cov_max[:, j])
        )
        RIP_time = RIP_time.at[:, j].set(
            jnp.where(wk_dgvm, zero, RIP_time[:, j])
        )

        # --- 1.5 Reinitialize vegetation characteristics (:214-232) ---
        ind = ind.at[:, j].set(jnp.where(was_killed, zero, ind[:, j]))
        cn_ind = cn_ind.at[:, j].set(
            jnp.where(was_killed, zero, cn_ind[:, j])
        )
        senescence = senescence.at[:, j].set(
            jnp.where(was_killed, False, senescence[:, j])
        )
        age = age.at[:, j].set(jnp.where(was_killed, zero, age[:, j]))
        when_growthinit = when_growthinit.at[:, j].set(
            jnp.where(was_killed, C.LARGE_VALUE, when_growthinit[:, j])
        )
        everywhere = everywhere.at[:, j].set(
            jnp.where(was_killed, zero, everywhere[:, j])
        )

        # --- 1.6 Update leaf ages (:235-244) ---
        wk_la = was_killed[:, None]                         # (npts,1)
        leaf_age = leaf_age.at[:, j, :].set(
            jnp.where(wk_la, zero, leaf_age[:, j, :])
        )
        leaf_frac = leaf_frac.at[:, j, :].set(
            jnp.where(wk_la, zero, leaf_frac[:, j, :])
        )

        # --- 1.7 diagnostic WRITE — omitted (no numeric output) ---

    return Outputs(
        senescence=senescence,
        PFTpresent=PFTpresent,
        cn_ind=cn_ind,
        ind=ind,
        RIP_time=RIP_time,
        age=age,
        when_growthinit=when_growthinit,
        everywhere=everywhere,
        veget_cov_max=veget_cov_max,
        npp_longterm=npp_longterm,
        leaf_age=leaf_age,
        leaf_frac=leaf_frac,
        biomass=biomass,
        bm_to_litter=bm_to_litter,
    )


# --- JIT wrapper — static_argnames covers the trace-only probe_id; the mode
#     flags are int 0/1 traced inputs (see `kill` body for the coercion). ---
JITTED_OP = jax.jit(
    kill,
    static_argnames=("probe_id",),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""
    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        lm_lastyearmax=f64("lm_lastyearmax"),
        senescence=jnp.asarray(draw.senescence.data, dtype=jnp.bool_),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=jnp.bool_),
        cn_ind=f64("cn_ind"),
        ind=f64("ind"),
        RIP_time=f64("RIP_time"),
        age=f64("age"),
        when_growthinit=f64("when_growthinit"),
        everywhere=f64("everywhere"),
        veget_cov_max=f64("veget_cov_max"),
        npp_longterm=f64("npp_longterm"),
        leaf_age=f64("leaf_age"),
        leaf_frac=f64("leaf_frac"),
        biomass=f64("biomass"),
        bm_to_litter=f64("bm_to_litter"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from the
# `(seed, npts, mode_index)` triple via the sibling sampler atom, then runs the
# JIT-compiled JAX op and returns one ndarray per declared output port.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}.

    Logical ports (`senescence`, `PFTpresent`) are returned as `bool` ndarrays;
    the oracle parses them from integer 0/1 tokens and aligns dtype.
    """
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.probe_id,
        ok_dgvm_i=int(draw.ok_dgvm),
        lpj_gap_const_mort_i=int(draw.lpj_gap_const_mort),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
