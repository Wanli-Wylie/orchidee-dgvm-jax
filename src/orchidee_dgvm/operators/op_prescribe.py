"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `prescribe`.

Vendored from the contract-stress-test round-001 writing-jax workspace (see
resources/explorations/contract-stress-test/.../prescribe/jax_op.py on the
`main` branch). The numerical body is unchanged; the framework `run` shim
at the bottom is the only addition. `OUTPUT_PORTS` is lifted here from the
original `alignment_run.py` so the port list lives next to the op rather than
in a harness.

Source-of-record
----------------
`SUBROUTINE prescribe` @
`source/orchidee/ORCHIDEE/src_stomate/stomate_prescribe.f90:90-346` @
commit `79e97066f747f84894ecdbcbda0d54f9f7db5d18` (anyearth monorepo HEAD).
Lifecycle helper `SUBROUTINE prescribe_clear` @ `:52-54` resets the module-
scope SAVE flag `firstcall_prescribe`.

Pattern composition: prescribe = D2 (mode-flag gates) o D1 (per-cell /
per-PFT predicates) o A5 (per-PFT static-unrolled per-cell columnwise
arithmetic). Per-cell, per-PFT — no cross-cell read-after-write.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `Inputs` `.shape[0]`.
- `nvm`       : runtime-generic — PFT closure tables wire-staged.
- `nparts`    : preserved-as-source — read from `biomass.shape[2]`.
- `nelements` : preserved-as-source — read from `biomass.shape[3]`.
- `nleafages` : preserved-as-source — read from `leaf_frac.shape[2]`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_prescribe import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 8 INTENT(inout) ports, in the round-002 probe's
# stdout-emission order. Vendored from the original `alignment_run.py`
# `OUTPUT_PORTS` constant so the port list lives next to the op.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "PFTpresent", "everywhere", "when_growthinit", "biomass",
    "leaf_frac", "ind", "cn_ind", "co2_to_bm",
)


# ---------------------------------------------------------------------------
# Closures classvar — Pattern A (compile-time-class-attribute-bake).
# Carries ONLY parameter assignments: source-pinned physical-parameter scalars
# and 0-based compartment index constants. NO shape axis is baked here.
# ---------------------------------------------------------------------------
class Closures:
    """Source-pinned numeric/index closures `prescribe` reads from sibling
    ORCHIDEE modules. Each value is line-mapped to the source-of-record at
    commit 79e97066....

    Physical-parameter scalars are `SAVE` scalars in `constantes_var.f90` with
    an `=` initializer default; `pipe_*` and `bm_sapl_rescale` are
    namelist-overridable (`pipe.def` / run namelist). This candidate bakes the
    source-default literal — its differential evidence holds for the
    source-default deployment only.
    """

    # --- definitional constants (constantes_var.f90) -----------------------
    PI: ClassVar[float] = 3.141592653589793238            # :216  pi
    ZERO: ClassVar[float] = 0.0                            # :218  zero
    UN: ClassVar[float] = 1.0                              # :220  un
    MIN_STOMATE: ClassVar[float] = 1.0e-8                  # :130  min_stomate
    LARGE_VALUE: ClassVar[float] = 1.0e33                  # :131  large_value

    # --- pipe-model physical parameters (constantes_var.f90, namelist-tunable)
    PIPE_TUNE1: ClassVar[float] = 100.0                    # :819  pipe_tune1
    PIPE_TUNE2: ClassVar[float] = 40.0                     # :821  pipe_tune2
    PIPE_TUNE3: ClassVar[float] = 0.5                      # :823  pipe_tune3
    PIPE_DENSITY: ClassVar[float] = 2.0e5                  # :827  pipe_density
    PIPE_TUNE_EXP_COEFF: ClassVar[float] = 1.6             # :831  pipe_tune_exp_coeff
    BM_SAPL_RESCALE: ClassVar[float] = 40.0                # :1028 bm_sapl_rescale

    # --- 0-based compartment index constants (Fortran 1-based) -------------
    ILEAF: ClassVar[int] = 0       # :153  Fortran ileaf = 1
    ISAPABOVE: ClassVar[int] = 1   # :154  Fortran isapabove = 2
    ISAPBELOW: ClassVar[int] = 2   # :155  Fortran isapbelow = 3
    IHEARTABOVE: ClassVar[int] = 3 # :156  Fortran iheartabove = 4
    IHEARTBELOW: ClassVar[int] = 4 # :157  Fortran iheartbelow = 5
    ICARBRES: ClassVar[int] = 7    # :160  Fortran icarbres = 8
    ICARBON: ClassVar[int] = 0     # :186  Fortran icarbon = 1


# ---------------------------------------------------------------------------
# Typed pytree dataclasses — plain @dataclass(frozen=True) + manual
# register_dataclass.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """`prescribe` input port surface.

    The 2 source INTENT(in) + 8 source INTENT(inout) ports of
    `stomate_prescribe.f90:98-115`, plus the per-PFT closure tables the
    round-002 probe wire-stages.
    """

    # --- source INTENT(in) ports ------------------------------------------
    veget_cov_max: jax.Array   # (npts, nvm)            :99   coverage frac 0-1
    dt: jax.Array              # ()  scalar             :100  time step (days)
    # --- source INTENT(inout) ports ---------------------------------------
    PFTpresent: jax.Array      # (npts, nvm)  bool      :105  PFT present
    everywhere: jax.Array      # (npts, nvm)            :106  PFT-everywhere ind
    when_growthinit: jax.Array # (npts, nvm)            :107  days since season
    biomass: jax.Array         # (npts,nvm,nparts,nelements) :108  gC m-2
    leaf_frac: jax.Array       # (npts, nvm, nleafages) :109  leaf-age fraction
    ind: jax.Array             # (npts, nvm)            :110  individual density
    cn_ind: jax.Array          # (npts, nvm)            :111  crown area / indiv
    co2_to_bm: jax.Array       # (npts, nvm)            :112  co2 to biomass
    # --- per-PFT closure tables (wire-staged) -----------------------------
    natural: jax.Array         # (nvm,)  bool   pft_parameters_var.f90:76
    is_tree: jax.Array         # (nvm,)  bool   pft_parameters_var.f90:61
    pheno_code: jax.Array      # (nvm,)  int  0='none', !=0 seasonal  :58
    maxdia: jax.Array          # (nvm,)         pft_parameters_var.f90:689
    bm_sapl: jax.Array         # (nvm,nparts,nelements)  pft_parameters_var.f90:683


@dataclass(frozen=True)
class Outputs:
    """`prescribe` output port surface — the 8 source INTENT(inout) ports
    re-emitted post-update.
    """

    PFTpresent: jax.Array       # (npts, nvm)  bool
    everywhere: jax.Array       # (npts, nvm)
    when_growthinit: jax.Array  # (npts, nvm)
    biomass: jax.Array          # (npts, nvm, nparts, nelements)
    leaf_frac: jax.Array        # (npts, nvm, nleafages)
    ind: jax.Array              # (npts, nvm)
    cn_ind: jax.Array           # (npts, nvm)
    co2_to_bm: jax.Array        # (npts, nvm)


jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[
        "veget_cov_max", "dt", "PFTpresent", "everywhere", "when_growthinit",
        "biomass", "leaf_frac", "ind", "cn_ind", "co2_to_bm",
        "natural", "is_tree", "pheno_code", "maxdia", "bm_sapl",
    ],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=[
        "PFTpresent", "everywhere", "when_growthinit", "biomass",
        "leaf_frac", "ind", "cn_ind", "co2_to_bm",
    ],
    meta_fields=[],
)


# ---------------------------------------------------------------------------
# The operator function.
# ---------------------------------------------------------------------------
def prescribe(
    inputs: Inputs,
    *,
    ok_dgvm_i: int = 0,
    lpj_gap_const_mort_i: int = 1,
    restart_none_i: int = 1,
    probe_id: str = "",
) -> Outputs:
    """Re-implement `SUBROUTINE prescribe` (`stomate_prescribe.f90:90-346`).

    Parameters
    ----------
    inputs
        The typed `Inputs` pytree (port surface + wire-staged PFT tables).
    ok_dgvm_i, lpj_gap_const_mort_i, restart_none_i
        Mode flags (0/1). Static `mode_param` keywords — folded at trace time.
        `ok_dgvm` / `lpj_gap_const_mort` gate the L1 crown-area block
        (`:130`) and the first-call static-veg gate (`:270`).  `restart_none_i`
        models `TRIM(stom_restname_in)=='NONE'` (`:255`) — with
        `firstcall_prescribe` taken TRUE (the probe resets it per case via
        `prescribe_clear`).
    probe_id
        Trace-only label; not consumed by the body.

    Returns
    -------
    Outputs
        The 8 source INTENT(inout) ports re-emitted post-update.
    """
    C = Closures
    del probe_id  # trace-only token; not numerically consumed.

    # Mode flags — scalar Python ints folded at trace time (D2-static).
    ok_dgvm = ok_dgvm_i != 0
    lpj_gap_const_mort = lpj_gap_const_mort_i != 0
    restart_none = restart_none_i != 0
    # `firstcall_prescribe` is the module SAVE flag; the round-002 probe calls
    # `prescribe_clear` before every case so it is TRUE per case.
    firstcall = True

    veget = inputs.veget_cov_max
    npts, nvm = veget.shape          # `npts` & `nvm` read from .shape.
    nparts = inputs.biomass.shape[2]
    nelements = inputs.biomass.shape[3]
    nleafages = inputs.leaf_frac.shape[2]

    # Working copies of the INTENT(inout) ports (Fortran mutates in place;
    # JAX is functional — we thread immutable updates).
    PFTpresent = inputs.PFTpresent
    everywhere = inputs.everywhere
    when_growthinit = inputs.when_growthinit
    biomass = inputs.biomass
    leaf_frac = inputs.leaf_frac
    ind = inputs.ind
    cn_ind = inputs.cn_ind
    co2_to_bm = inputs.co2_to_bm

    natural = inputs.natural
    is_tree = inputs.is_tree
    pheno_code = inputs.pheno_code
    maxdia = inputs.maxdia
    bm_sapl = inputs.bm_sapl

    # =====================================================================
    # Block 1 — crown area + density update. Source `:126-248`, `DO j=2,nvm`.
    # PFT loop static-unrolled (`for j in range(1, nvm)`); the j=0 (Fortran
    # j=1, bare soil) slot is never entered by `DO j=2,nvm` (`:126`).
    # =====================================================================
    for j in range(1, nvm):
        # L1 gate `:130`  IF ((.NOT.ok_dgvm .AND. lpj_gap_const_mort)
        #                      .OR. (.NOT.natural(j))) THEN
        l1_scalar = (not ok_dgvm) and lpj_gap_const_mort   # Python bool
        gate_l1 = jnp.asarray(l1_scalar, dtype=bool) | (~natural[j])  # () bool

        vmax_j = veget[:, j]                              # (npts,)
        vmax_pos = vmax_j > C.ZERO                        # (npts,)  `:148/:226`

        # --- `:136`  cn_ind(:,j) = zero  (under the L1 gate) --------------
        cn_j_new = jnp.where(gate_l1, jnp.zeros_like(vmax_j), cn_ind[:, j])

        # --- `:138`  IF (is_tree(j)) THEN  (per-PFT predicate) -----------
        # `:152-153`  woodmass = (sapabove+sapbelow+heartabove+heartbelow)
        #                        * veget_cov_max
        woodmass = (
            biomass[:, j, C.ISAPABOVE, C.ICARBON]
            + biomass[:, j, C.ISAPBELOW, C.ICARBON]
            + biomass[:, j, C.IHEARTABOVE, C.ICARBON]
            + biomass[:, j, C.IHEARTBELOW, C.ICARBON]
        ) * vmax_j                                        # (npts,)

        wood_pos = woodmass > C.MIN_STOMATE               # (npts,)  `:155`

        # `:167-168`  ind = woodmass / (pipe_density*pi/4*pipe_tune2
        #                               * maxdia(j)**(2+pipe_tune3))
        denom_ind = (
            C.PIPE_DENSITY * C.PI / 4.0 * C.PIPE_TUNE2
            * maxdia[j] ** (2.0 + C.PIPE_TUNE3)
        )
        ind_wood = woodmass / denom_ind                   # (npts,)

        # `:172`  woodmass_ind = woodmass / ind
        woodmass_ind_a = woodmass / ind_wood              # (npts,)
        # `:176-177`  dia = (woodmass_ind/(pipe_density*pi/4*pipe_tune2))
        #                    ** (un/(2+pipe_tune3))
        dia_a = (
            woodmass_ind_a / (C.PIPE_DENSITY * C.PI / 4.0 * C.PIPE_TUNE2)
        ) ** (C.UN / (2.0 + C.PIPE_TUNE3))
        # `:182`  cn_ind = pipe_tune1 * MIN(maxdia(j),dia)**pipe_tune_exp_coeff
        cn_a = C.PIPE_TUNE1 * jnp.minimum(maxdia[j], dia_a) ** C.PIPE_TUNE_EXP_COEFF

        # `:186`  IF (cn_ind*ind .GT. 1.002*veget_cov_max) THEN
        recalc = (cn_a * ind_wood) > (1.002 * vmax_j)     # (npts,)

        # `:188` (recalc TRUE arm):  ind = veget_cov_max / cn_ind
        ind_recalc = vmax_j / cn_a
        # `:192-195` (recalc FALSE arm):
        ratio = C.PIPE_TUNE_EXP_COEFF / (2.0 + C.PIPE_TUNE3)
        ind_else = (
            vmax_j
            / (
                C.PIPE_TUNE1
                * (woodmass / (C.PIPE_DENSITY * C.PI / 4.0 * C.PIPE_TUNE2))
                ** ratio
            )
        ) ** (1.0 / (1.0 - ratio))
        # `:198`  woodmass_ind = woodmass / ind   (FALSE arm)
        woodmass_ind_b = woodmass / ind_else
        # `:200-201`  dia = (woodmass_ind/(pipe_density*pi/4*pipe_tune2))
        #                    ** (un/(2+pipe_tune3))   (FALSE arm)
        dia_b = (
            woodmass_ind_b / (C.PIPE_DENSITY * C.PI / 4.0 * C.PIPE_TUNE2)
        ) ** (C.UN / (2.0 + C.PIPE_TUNE3))
        # `:204`  cn_ind = pipe_tune1*MIN(maxdia(j),dia)**pipe_tune_exp_coeff
        cn_b = C.PIPE_TUNE1 * jnp.minimum(maxdia[j], dia_b) ** C.PIPE_TUNE_EXP_COEFF

        # `:186-206`  merge the recalc IF/ELSE:
        ind_wood_pos = jnp.where(recalc, ind_recalc, ind_else)
        cn_wood_pos = jnp.where(recalc, cn_a, cn_b)

        # `:208-213`  ELSE arm of `IF (woodmass .GT. min_stomate)`:
        #   dia = maxdia(j);  cn_ind = pipe_tune1*MIN(maxdia,dia)**exp_coeff
        cn_wood_zero = C.PIPE_TUNE1 * maxdia[j] ** C.PIPE_TUNE_EXP_COEFF
        cn_wood_zero = jnp.broadcast_to(cn_wood_zero, vmax_j.shape)
        ind_wood_zero = ind[:, j]

        # `:155-214`  merge `IF (woodmass .GT. min_stomate)`:
        ind_tree_cell = jnp.where(wood_pos, ind_wood_pos, ind_wood_zero)
        cn_tree_cell = jnp.where(wood_pos, cn_wood_pos, cn_wood_zero)

        # `:148`  the whole tree per-cell block runs only under
        #         `IF (veget_cov_max(i,j) .GT. zero)`; otherwise cn/ind keep
        #         their entry value (cn was zeroed at `:136`).
        cn_tree = jnp.where(vmax_pos, cn_tree_cell, cn_j_new)
        ind_tree = jnp.where(vmax_pos, ind_tree_cell, ind[:, j])

        # --- grass branch `:220-228` -------------------------------------
        # `:226-228`  WHERE (veget_cov_max(:,j) > zero) cn_ind(:,j) = un
        cn_grass = jnp.where(vmax_pos, C.UN, cn_j_new)
        # the grass branch does not touch `ind` in block 1.1.
        ind_grass = ind[:, j]

        # `:138`  merge tree vs grass (per-PFT predicate is_tree(j)):
        cn_after_crown = jnp.where(is_tree[j], cn_tree, cn_grass)
        ind_after_crown = jnp.where(is_tree[j], ind_tree, ind_grass)

        # --- `:236-244`  density-of-individuals WHERE/ELSEWHERE ----------
        #   WHERE (veget_cov_max(:,j) > zero)  ind(:,j) = veget/cn_ind
        #   ELSEWHERE                          ind(:,j) = zero
        ind_density = jnp.where(
            vmax_pos,
            vmax_j / cn_after_crown,
            jnp.zeros_like(vmax_j),
        )

        # --- commit Block 1 under the L1 gate `:130-246` -----------------
        cn_j_final = jnp.where(gate_l1, cn_after_crown, cn_ind[:, j])
        ind_j_final = jnp.where(gate_l1, ind_density, ind[:, j])

        cn_ind = cn_ind.at[:, j].set(cn_j_final)
        ind = ind.at[:, j].set(ind_j_final)

    # =====================================================================
    # Block 2 — first-call initialization. Source `:255-342`.
    # IF (firstcall_prescribe .AND. TRIM(stom_restname_in)=='NONE') THEN
    # The `printlev`-gated WRITE block `:257-263` is a diagnostic, omitted.
    # =====================================================================
    do_firstcall = firstcall and restart_none      # Python bool (D2-static)

    if do_firstcall:
        for j in range(1, nvm):                    # `:265`  DO j=2,nvm
            vmax_j = veget[:, j]                    # (npts,)

            # `:270-271`  static-veg gate:
            #   IF ( (.NOT.ok_dgvm)
            #        .OR. ((.NOT.natural(j)) .AND. (veget > min_stomate)) )
            sv_scalar = jnp.asarray(not ok_dgvm, dtype=bool)
            gate_sv = sv_scalar | (
                (~natural[j]) & (vmax_j > C.MIN_STOMATE)
            )                                       # (npts,)

            # SUM(biomass(i,j,:,icarbon))  — `:280`/`:313`
            sum_bm_carbon = jnp.sum(
                biomass[:, j, :, C.ICARBON], axis=-1
            )                                       # (npts,)

            # ----- `:278-305`  tree-PFT prescription -----------------------
            tree_init = (
                is_tree[j]
                & (vmax_j > C.MIN_STOMATE)
                & (sum_bm_carbon <= C.MIN_STOMATE)
            )                                       # (npts,)

            # `:282-286`  biomass(i,j,:,:) = bm_sapl_rescale*bm_sapl*ind/veget
            bm_pres = (
                C.BM_SAPL_RESCALE
                * bm_sapl[j][None, :, :]            # (1,nparts,nelements)
                * ind[:, j][:, None, None]          # (npts,1,1)
            ) / vmax_j[:, None, None]               # (npts,nparts,nelements)
            bm_tree_cell = jnp.where(
                (vmax_j > C.MIN_STOMATE)[:, None, None],
                bm_pres,
                jnp.zeros_like(bm_pres),
            )

            # `:289-290`  leaf_frac(i,j,:)=zero ; leaf_frac(i,j,1)=un
            lf_tree = jnp.zeros((npts, nleafages), dtype=leaf_frac.dtype)
            lf_tree = lf_tree.at[:, 0].set(C.UN)

            # `:297-302`  IF (pheno_model(j) .NE. 'none') THEN
            #   biomass(i,j,ileaf,icarbon) = zero ; leaf_frac(i,j,1) = zero
            is_seasonal = pheno_code[j] != 0        # () bool, per-PFT
            bm_tree_cell = bm_tree_cell.at[:, C.ILEAF, C.ICARBON].set(
                jnp.where(
                    is_seasonal,
                    jnp.zeros_like(bm_tree_cell[:, C.ILEAF, C.ICARBON]),
                    bm_tree_cell[:, C.ILEAF, C.ICARBON],
                )
            )
            lf_tree = lf_tree.at[:, 0].set(
                jnp.where(is_seasonal, jnp.zeros_like(lf_tree[:, 0]),
                          lf_tree[:, 0])
            )

            # `:293`  when_growthinit(i,j) = large_value
            wgi_tree = jnp.broadcast_to(
                jnp.asarray(C.LARGE_VALUE, dtype=when_growthinit.dtype),
                vmax_j.shape,
            )
            # `:304`  co2_to_bm += SUM(biomass(i,j,:,icarbon)) / dt
            co2_tree = co2_to_bm[:, j] + (
                jnp.sum(bm_tree_cell[:, :, C.ICARBON], axis=-1) / inputs.dt
            )

            # ----- `:311-325`  grass-PFT prescription ----------------------
            grass_init = (
                (~is_tree[j])
                & (vmax_j > C.MIN_STOMATE)
                & (sum_bm_carbon <= C.MIN_STOMATE)
            )                                       # (npts,)

            # `:315`  biomass(i,j,icarbres,:) = bm_sapl(j,icarbres,:)*ind/veget
            bm_grass_carbres = (
                bm_sapl[j, C.ICARBRES, :][None, :]  # (1,nelements)
                * ind[:, j][:, None]                # (npts,1)
            ) / vmax_j[:, None]                     # (npts,nelements)

            # `:318-319`  leaf_frac(i,j,:)=zero ; leaf_frac(i,j,1)=un
            lf_grass = jnp.zeros((npts, nleafages), dtype=leaf_frac.dtype)
            lf_grass = lf_grass.at[:, 0].set(C.UN)

            # `:322`  when_growthinit(i,j) = large_value
            wgi_grass = jnp.broadcast_to(
                jnp.asarray(C.LARGE_VALUE, dtype=when_growthinit.dtype),
                vmax_j.shape,
            )
            # `:324`  co2_to_bm += biomass(i,j,icarbres,icarbon) / dt
            co2_grass = co2_to_bm[:, j] + (
                bm_grass_carbres[:, C.ICARBON] / inputs.dt
            )

            # ----- merge tree / grass / no-prescription per cell -----------
            bm_j = biomass[:, j, :, :]               # (npts,nparts,nelements)
            bm_j = jnp.where(tree_init[:, None, None], bm_tree_cell, bm_j)
            bm_grass_full = bm_j.at[:, C.ICARBRES, :].set(bm_grass_carbres)
            bm_j = jnp.where(grass_init[:, None, None], bm_grass_full, bm_j)

            # leaf_frac(i,j,:)
            lf_j = leaf_frac[:, j, :]                # (npts,nleafages)
            lf_j = jnp.where(tree_init[:, None], lf_tree, lf_j)
            lf_j = jnp.where(grass_init[:, None], lf_grass, lf_j)

            # when_growthinit(i,j)
            wgi_j = when_growthinit[:, j]
            wgi_j = jnp.where(tree_init, wgi_tree, wgi_j)
            wgi_j = jnp.where(grass_init, wgi_grass, wgi_j)

            # co2_to_bm(i,j)
            co2_j = co2_to_bm[:, j]
            co2_j = jnp.where(tree_init, co2_tree, co2_j)
            co2_j = jnp.where(grass_init, co2_grass, co2_j)

            # ----- `:331-334`  declare PFT present everywhere --------------
            decl = vmax_j > C.MIN_STOMATE            # (npts,)
            pft_j = jnp.where(decl, jnp.asarray(True), PFTpresent[:, j])
            ew_j = jnp.where(decl, C.UN, everywhere[:, j])

            # ----- commit Block 2 under the static-veg gate `:270` --------
            biomass = biomass.at[:, j, :, :].set(
                jnp.where(gate_sv[:, None, None], bm_j, biomass[:, j, :, :])
            )
            leaf_frac = leaf_frac.at[:, j, :].set(
                jnp.where(gate_sv[:, None], lf_j, leaf_frac[:, j, :])
            )
            when_growthinit = when_growthinit.at[:, j].set(
                jnp.where(gate_sv, wgi_j, when_growthinit[:, j])
            )
            co2_to_bm = co2_to_bm.at[:, j].set(
                jnp.where(gate_sv, co2_j, co2_to_bm[:, j])
            )
            PFTpresent = PFTpresent.at[:, j].set(
                jnp.where(gate_sv, pft_j, PFTpresent[:, j])
            )
            everywhere = everywhere.at[:, j].set(
                jnp.where(gate_sv, ew_j, everywhere[:, j])
            )

    # `:344`  firstcall_prescribe = .FALSE.  — module SAVE flag; the JAX
    # candidate carries no persistent state, so this is a no-op here.

    return Outputs(
        PFTpresent=PFTpresent,
        everywhere=everywhere,
        when_growthinit=when_growthinit,
        biomass=biomass,
        leaf_frac=leaf_frac,
        ind=ind,
        cn_ind=cn_ind,
        co2_to_bm=co2_to_bm,
    )


# --- JIT wrapper — static_argnames covers the trace token + the 3 mode flags;
#     the flags genuinely change graph structure -> static. ---
JITTED_OP = jax.jit(
    prescribe,
    static_argnames=("probe_id", "ok_dgvm_i", "lpj_gap_const_mort_i",
                     "restart_none_i"),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`.

    Pure representation transform — no aggregation, no re-seeding. Per-field
    dtype is fixed by the port table: float64 for value ports, bool for
    logical ports, int32 for `pheno_code`.
    """
    return Inputs(
        veget_cov_max=jnp.asarray(draw.veget_cov_max.data, dtype=jnp.float64),
        dt=jnp.asarray(float(draw.dt.data), dtype=jnp.float64),
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=bool),
        everywhere=jnp.asarray(draw.everywhere.data, dtype=jnp.float64),
        when_growthinit=jnp.asarray(draw.when_growthinit.data, dtype=jnp.float64),
        biomass=jnp.asarray(draw.biomass.data, dtype=jnp.float64),
        leaf_frac=jnp.asarray(draw.leaf_frac.data, dtype=jnp.float64),
        ind=jnp.asarray(draw.ind.data, dtype=jnp.float64),
        cn_ind=jnp.asarray(draw.cn_ind.data, dtype=jnp.float64),
        co2_to_bm=jnp.asarray(draw.co2_to_bm.data, dtype=jnp.float64),
        natural=jnp.asarray(draw.closure["pft_natural"], dtype=bool),
        is_tree=jnp.asarray(draw.closure["pft_is_tree"], dtype=bool),
        pheno_code=jnp.asarray(draw.closure["pft_pheno_code"], dtype=jnp.int32),
        maxdia=jnp.asarray(draw.closure["pft_maxdia"], dtype=jnp.float64),
        bm_sapl=jnp.asarray(draw.closure["pft_bm_sapl"], dtype=jnp.float64),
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
        probe_id=draw.arm_name,
        ok_dgvm_i=int(draw.ok_dgvm),
        lpj_gap_const_mort_i=int(draw.lpj_gap_const_mort),
        restart_none_i=int(draw.restart_none),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
