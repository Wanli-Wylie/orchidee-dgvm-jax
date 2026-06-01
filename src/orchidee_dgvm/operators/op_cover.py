"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `cover`.

Vendored numerical body from `_cover_full_state` in
`resources/explorations/v1-archived/K-operator-composition/rounds/round-005/
outputs/composition/jax_composer.py` (lines 1219-1374 on `main`). The chain-
composer version takes a `ChainState` pytree plus `veget_cov_max_old` and
`co2_fire` as kwargs; this standalone atomic version flattens the chain-state
into an explicit `Inputs` dataclass whose fields mirror the source-of-record
arglist (probe_chain.F90:1372-1394).

Source-of-record
----------------
`SUBROUTINE cover` extracted verbatim from
`probe_chain.F90:1372-1561` (which itself reproduces
`src_stomate/lpj_cover.f90` verbatim) at ORCHIDEE monorepo commit
`79e97066f747f84894ecdbcbda0d54f9f7db5d18`.

Shape-axis encoding
-------------------
- `npts`      : runtime-generic — read from `Inputs` `.shape[0]`.
- `nvm`       : runtime-generic — read from `veget_cov_max.shape[1]`.
- `nparts`    : preserved-as-source — read from `biomass.shape[2]`.
- `nelements` : preserved-as-source — read from `biomass.shape[3]`.
- `nlitt`     : preserved-as-source — read from `litter.shape[1]`.
- `nlevs`     : preserved-as-source — read from `litter.shape[3]`.
- `ncarb`     : preserved-as-source — read from `carbon.shape[1]`.

Mode flag
---------
`ok_dgvm` (Python int 0/1) gates the entire body. When 0, every output port
equals its input (the F90 `IF (ok_dgvm) THEN ... END IF` wrap at L1426 makes
cover a no-op). Static keyword argument; folded at trace time.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_cover import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 15 INTENT(inout) ports, in the source arglist
# order (probe_cover.F90 stdout-emission order).
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "lai",
    "litter", "carbon", "biomass",
    "veget_cov_max",
    "turnover_daily", "bm_to_litter",
    "co2_to_bm", "co2_fire",
    "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
    "resp_maint", "resp_growth", "gpp_daily",
)


# ---------------------------------------------------------------------------
# Closures classvar — Pattern A (compile-time-class-attribute-bake).
# Carries the source-pinned numeric/index constants cover reads.
# ---------------------------------------------------------------------------
class Closures:
    """Source-pinned numeric/index closures cover reads from sibling
    ORCHIDEE modules. Each value is line-mapped to the source-of-record at
    commit 79e97066....
    """

    # --- definitional constants (constantes_var.f90) -----------------------
    ZERO: ClassVar[float] = 0.0                            # :218
    UN: ClassVar[float] = 1.0                              # :220
    MIN_STOMATE: ClassVar[float] = 1.0e-8                  # :130

    # --- 0-based compartment index constants (Fortran 1-based) -------------
    IBARE_SECHIBA: ClassVar[int] = 0   # F90 ibare_sechiba = 1
    ICARBON: ClassVar[int] = 0         # F90 icarbon = 1


# ---------------------------------------------------------------------------
# Typed pytree dataclasses.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """`cover` input port surface (source-arglist order)."""

    # --- source INTENT(in) ports ------------------------------------------
    cn_ind: jax.Array              # (npts, nvm)
    ind: jax.Array                 # (npts, nvm)
    veget_cov_max_old: jax.Array   # (npts, nvm)
    # --- source INTENT(inout) ports ---------------------------------------
    lai: jax.Array                 # (npts, nvm)
    litter: jax.Array              # (npts, nlitt, nvm, nlevs, nelements)
    carbon: jax.Array              # (npts, ncarb, nvm)
    biomass: jax.Array             # (npts, nvm, nparts, nelements)
    veget_cov_max: jax.Array       # (npts, nvm)
    turnover_daily: jax.Array      # (npts, nvm, nparts, nelements)
    bm_to_litter: jax.Array        # (npts, nvm, nparts, nelements)
    co2_to_bm: jax.Array           # (npts, nvm)
    co2_fire: jax.Array            # (npts, nvm)
    resp_hetero: jax.Array         # (npts, nvm)
    resp_hetero_litter: jax.Array  # (npts, nvm)
    resp_hetero_soil: jax.Array    # (npts, nvm)
    resp_maint: jax.Array          # (npts, nvm)
    resp_growth: jax.Array         # (npts, nvm)
    gpp_daily: jax.Array           # (npts, nvm)
    # --- per-PFT closure table (wire-staged) ------------------------------
    natural: jax.Array             # (nvm,) bool


@dataclass(frozen=True)
class Outputs:
    """`cover` output port surface — the 15 source INTENT(inout) ports
    re-emitted post-update.
    """

    lai: jax.Array
    litter: jax.Array
    carbon: jax.Array
    biomass: jax.Array
    veget_cov_max: jax.Array
    turnover_daily: jax.Array
    bm_to_litter: jax.Array
    co2_to_bm: jax.Array
    co2_fire: jax.Array
    resp_hetero: jax.Array
    resp_hetero_litter: jax.Array
    resp_hetero_soil: jax.Array
    resp_maint: jax.Array
    resp_growth: jax.Array
    gpp_daily: jax.Array


jax.tree_util.register_dataclass(
    Inputs,
    data_fields=[
        "cn_ind", "ind", "veget_cov_max_old",
        "lai", "litter", "carbon", "biomass", "veget_cov_max",
        "turnover_daily", "bm_to_litter",
        "co2_to_bm", "co2_fire",
        "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
        "resp_maint", "resp_growth", "gpp_daily",
        "natural",
    ],
    meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs,
    data_fields=list(OUTPUT_PORTS),
    meta_fields=[],
)


# ---------------------------------------------------------------------------
# Helpers vendored from jax_composer.py.
# ---------------------------------------------------------------------------
def _safe_div(x: jax.Array) -> jax.Array:
    """jax_composer.py:310-311 — divisor guard."""
    return jnp.where(jnp.abs(x) > 0.0, x, 1.0)


# ---------------------------------------------------------------------------
# The operator function.
# ---------------------------------------------------------------------------
def cover(
    inputs: Inputs,
    *,
    ok_dgvm_i: int = 1,
    probe_id: str = "",
) -> Outputs:
    """Re-implement SUBROUTINE cover (probe_chain.F90:1372-1561).

    Parameters
    ----------
    inputs
        The typed `Inputs` pytree (port surface + wire-staged `natural` table).
    ok_dgvm_i
        Mode flag (0/1). Static keyword — folded at trace time. When 0, the
        F90 `IF (ok_dgvm)` wrap (L1426) makes cover a no-op and every output
        equals its input.
    probe_id
        Trace-only label.

    Returns
    -------
    Outputs
        The 15 source INTENT(inout) ports re-emitted post-update.
    """
    C = Closures
    del probe_id

    # ----- Branch 1: ok_dgvm = .FALSE.  -> body is gated off; pass through.
    if ok_dgvm_i == 0:
        return Outputs(
            lai=inputs.lai,
            litter=inputs.litter,
            carbon=inputs.carbon,
            biomass=inputs.biomass,
            veget_cov_max=inputs.veget_cov_max,
            turnover_daily=inputs.turnover_daily,
            bm_to_litter=inputs.bm_to_litter,
            co2_to_bm=inputs.co2_to_bm,
            co2_fire=inputs.co2_fire,
            resp_hetero=inputs.resp_hetero,
            resp_hetero_litter=inputs.resp_hetero_litter,
            resp_hetero_soil=inputs.resp_hetero_soil,
            resp_maint=inputs.resp_maint,
            resp_growth=inputs.resp_growth,
            gpp_daily=inputs.gpp_daily,
        )

    # ----- Branch 2: ok_dgvm = .TRUE. -> the dilution-rescale body. --------
    # Vendored from jax_composer.py:_cover_full_state with the chain-state
    # field reads inlined to Inputs fields. `lai` is carried through as the
    # F90 body never reads/writes it.
    biomass = inputs.biomass
    ind = inputs.ind
    cn_ind = inputs.cn_ind
    veget_cov_max = inputs.veget_cov_max
    veget_cov_max_old = inputs.veget_cov_max_old
    lai = inputs.lai
    litter = inputs.litter
    carbon = inputs.carbon
    turnover_daily = inputs.turnover_daily
    bm_to_litter = inputs.bm_to_litter
    co2_to_bm = inputs.co2_to_bm
    co2_fire = inputs.co2_fire
    resp_hetero = inputs.resp_hetero
    resp_hetero_litter = inputs.resp_hetero_litter
    resp_hetero_soil = inputs.resp_hetero_soil
    resp_maint = inputs.resp_maint
    resp_growth = inputs.resp_growth
    gpp_daily = inputs.gpp_daily
    natural_arr_b = inputs.natural

    npts, nvm = ind.shape

    # §1.1 initial veget_cov_max (probe_chain.F90:1427-1453)
    pft_index = jnp.arange(nvm)
    natural_nonbare = natural_arr_b & (pft_index != C.IBARE_SECHIBA)
    agri_nonbare = (~natural_arr_b) & (pft_index != C.IBARE_SECHIBA)

    veget_cov_max = veget_cov_max.at[:, C.IBARE_SECHIBA].set(1.0)
    crown_cover = ind * cn_ind
    sum_natveg = jnp.sum(
        jnp.where(natural_nonbare[None, :], crown_cover, 0.0), axis=1
    )
    frac_nat = 1.0 - jnp.sum(
        jnp.where(agri_nonbare[None, :], veget_cov_max, 0.0), axis=1
    )

    do_reduce = (sum_natveg > frac_nat) & (frac_nat > C.MIN_STOMATE)
    nat_scale = jnp.where(do_reduce, frac_nat / _safe_div(sum_natveg), 1.0)
    veget_cov_max = jnp.where(
        natural_nonbare[None, :],
        crown_cover * nat_scale[:, None],
        veget_cov_max,
    )
    bare_cover = jnp.maximum(1.0 - jnp.sum(veget_cov_max[:, 1:], axis=1), 0.0)
    veget_cov_max = veget_cov_max.at[:, C.IBARE_SECHIBA].set(bare_cover)

    # §1.2 carbon-conservation dilution-rescale on cover delta (L1455-1534)
    delta = veget_cov_max - veget_cov_max_old
    donor_sum = jnp.sum(jnp.where(delta < 0.0, delta, 0.0), axis=1)
    donor = delta < -C.MIN_STOMATE
    donor_weight = jnp.where(donor, delta / _safe_div(donor_sum)[:, None], 0.0)

    tcarbon = (
        jnp.sum(biomass, axis=(2, 3))
        + jnp.sum(carbon, axis=1)
        + jnp.sum(litter, axis=(1, 3, 4))
        + jnp.sum(turnover_daily, axis=(2, 3))
        + jnp.sum(bm_to_litter, axis=(2, 3))
    )
    # co2flux_old / new are internal accumulators in the F90 body; the cross-
    # field coupling that touches state is the co2_fire dilution rescale at
    # L1527, which we thread.

    dilu_lit = jnp.einsum("ij,iljke->ilke", donor_weight, litter)
    dilu_soil_carbon = jnp.einsum("ij,icj->ic", donor_weight, carbon)
    dilu_tcarbon = jnp.einsum("ij,ij->i", donor_weight, tcarbon)
    dilu_turnover = jnp.einsum("ij,ijpe->ipe", donor_weight, turnover_daily)
    dilu_bm2l = jnp.einsum("ij,ijpe->ipe", donor_weight, bm_to_litter)
    dilu_gpp = jnp.einsum("ij,ij->i", donor_weight, gpp_daily)
    dilu_resp_growth = jnp.einsum("ij,ij->i", donor_weight, resp_growth)
    dilu_resp_maint = jnp.einsum("ij,ij->i", donor_weight, resp_maint)
    dilu_resp_hetero = jnp.einsum("ij,ij->i", donor_weight, resp_hetero)
    dilu_resp_hetero_litter = jnp.einsum(
        "ij,ij->i", donor_weight, resp_hetero_litter
    )
    dilu_resp_hetero_soil = jnp.einsum(
        "ij,ij->i", donor_weight, resp_hetero_soil
    )
    dilu_co2_to_bm = jnp.einsum("ij,ij->i", donor_weight, co2_to_bm)
    dilu_co2_fire = jnp.einsum("ij,ij->i", donor_weight, co2_fire)

    recip = delta > C.MIN_STOMATE
    recip5 = recip[:, None, :, None, None]
    safe_new_cover = _safe_div(veget_cov_max[:, None, :, None, None])
    litter_candidate = (
        litter * veget_cov_max_old[:, None, :, None, None]
        + dilu_lit[:, :, None, :, :] * delta[:, None, :, None, None]
    ) / safe_new_cover
    litter = jnp.where(recip5, litter_candidate, litter)

    recip3 = recip[:, None, :]
    safe_new_cover_carbon = _safe_div(veget_cov_max[:, None, :])
    carbon_candidate = (
        carbon * veget_cov_max_old[:, None, :]
        + dilu_soil_carbon[:, :, None] * delta[:, None, :]
    ) / safe_new_cover_carbon
    carbon = jnp.where(recip3, carbon_candidate, carbon)

    recip4 = recip[:, :, None, None]
    safe_new_cover_pool = _safe_div(veget_cov_max[:, :, None, None])
    turnover_daily = jnp.where(
        recip4,
        (turnover_daily * veget_cov_max_old[:, :, None, None]
         + dilu_turnover[:, None, :, :] * delta[:, :, None, None])
        / safe_new_cover_pool,
        turnover_daily,
    )
    bm_to_litter = jnp.where(
        recip4,
        (bm_to_litter * veget_cov_max_old[:, :, None, None]
         + dilu_bm2l[:, None, :, :] * delta[:, :, None, None])
        / safe_new_cover_pool,
        bm_to_litter,
    )

    def _rescale_2d(field, dilu):
        cand = (
            field * veget_cov_max_old + dilu[:, None] * delta
        ) / _safe_div(veget_cov_max)
        return jnp.where(recip, cand, field)

    gpp_daily = _rescale_2d(gpp_daily, dilu_gpp)
    resp_growth = _rescale_2d(resp_growth, dilu_resp_growth)
    resp_maint = _rescale_2d(resp_maint, dilu_resp_maint)
    resp_hetero = _rescale_2d(resp_hetero, dilu_resp_hetero)
    resp_hetero_litter = _rescale_2d(resp_hetero_litter, dilu_resp_hetero_litter)
    resp_hetero_soil = _rescale_2d(resp_hetero_soil, dilu_resp_hetero_soil)
    co2_to_bm = _rescale_2d(co2_to_bm, dilu_co2_to_bm)
    co2_fire = _rescale_2d(co2_fire, dilu_co2_fire)

    # biomass mass conservation (L1530-1532)
    biomass_mask = veget_cov_max > C.MIN_STOMATE
    biomass_candidate = (
        biomass * veget_cov_max_old[:, :, None, None]
    ) / _safe_div(veget_cov_max[:, :, None, None])
    biomass = jnp.where(biomass_mask[:, :, None, None], biomass_candidate, biomass)

    return Outputs(
        lai=lai,
        litter=litter,
        carbon=carbon,
        biomass=biomass,
        veget_cov_max=veget_cov_max,
        turnover_daily=turnover_daily,
        bm_to_litter=bm_to_litter,
        co2_to_bm=co2_to_bm,
        co2_fire=co2_fire,
        resp_hetero=resp_hetero,
        resp_hetero_litter=resp_hetero_litter,
        resp_hetero_soil=resp_hetero_soil,
        resp_maint=resp_maint,
        resp_growth=resp_growth,
        gpp_daily=gpp_daily,
    )


# --- JIT wrapper — static_argnames covers the trace token and the body-gate
#     mode flag (which controls a Python-level branch). ---
JITTED_OP = jax.jit(cover, static_argnames=("probe_id", "ok_dgvm_i"))


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""
    return Inputs(
        cn_ind=jnp.asarray(draw.cn_ind.data, dtype=jnp.float64),
        ind=jnp.asarray(draw.ind.data, dtype=jnp.float64),
        veget_cov_max_old=jnp.asarray(draw.veget_cov_max_old.data, dtype=jnp.float64),
        lai=jnp.asarray(draw.lai.data, dtype=jnp.float64),
        litter=jnp.asarray(draw.litter.data, dtype=jnp.float64),
        carbon=jnp.asarray(draw.carbon.data, dtype=jnp.float64),
        biomass=jnp.asarray(draw.biomass.data, dtype=jnp.float64),
        veget_cov_max=jnp.asarray(draw.veget_cov_max.data, dtype=jnp.float64),
        turnover_daily=jnp.asarray(draw.turnover_daily.data, dtype=jnp.float64),
        bm_to_litter=jnp.asarray(draw.bm_to_litter.data, dtype=jnp.float64),
        co2_to_bm=jnp.asarray(draw.co2_to_bm.data, dtype=jnp.float64),
        co2_fire=jnp.asarray(draw.co2_fire.data, dtype=jnp.float64),
        resp_hetero=jnp.asarray(draw.resp_hetero.data, dtype=jnp.float64),
        resp_hetero_litter=jnp.asarray(draw.resp_hetero_litter.data, dtype=jnp.float64),
        resp_hetero_soil=jnp.asarray(draw.resp_hetero_soil.data, dtype=jnp.float64),
        resp_maint=jnp.asarray(draw.resp_maint.data, dtype=jnp.float64),
        resp_growth=jnp.asarray(draw.resp_growth.data, dtype=jnp.float64),
        gpp_daily=jnp.asarray(draw.gpp_daily.data, dtype=jnp.float64),
        natural=jnp.asarray(draw.closure["pft_natural"], dtype=bool),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(
        op_inputs,
        probe_id=draw.arm_name,
        ok_dgvm_i=int(draw.ok_dgvm),
    )
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
