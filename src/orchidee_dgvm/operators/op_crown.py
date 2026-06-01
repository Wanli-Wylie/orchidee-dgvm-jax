"""JAX candidate re-implementation of ORCHIDEE SUBROUTINE `crown`.

Extracted from the round-005 chain composer's `_crown_full_state` at
`resources/explorations/v1-archived/K-operator-composition/rounds/round-005/
outputs/composition/jax_composer.py:1187-1216`.

Operator-target
---------------
`SUBROUTINE crown` (probe_chain.F90:1325-1363 / lpj_crown.f90). Pure
geometry: the pipe-model dia/height/cn_ind update for natural trees and
the constant `cn_ind=1` for grass slots.

Pattern composition: crown = D1 ∘ A5
- D1 : per-cell tree mask (`PFTpresent & live_wood`) and per-PFT
       table masks (`is_tree`, `natural`).
- A5 : the PFT axis `DO j = 2, nvm` is fused into a vectorised pft_loop
       mask broadcast over the npts axis.

Shape-axis encoding:
- `npts`      : runtime-generic — read from `.shape[0]` at trace time.
- `nvm`       : pinned — `Closures.NVM = 13`.
- `nparts`    : pinned — `Closures.NPARTS = 8`.
- `nelements` : pinned — `Closures.NELEMENTS = 1`.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from orchidee_dgvm.samplers.sampler_crown import draw_inputs

jax.config.update("jax_enable_x64", True)  # mandatory float64


# ===========================================================================
# Output-port surface — the 2 ports actually mutated by the body. The
# Fortran signature also declares veget_cov_max as INTENT(inout), but the
# body never writes to it (body-inactive INOUT); we drop it from the on-
# wire output surface so the JAX op and the Fortran probe agree on the
# minimal mutated set.
# ===========================================================================
OUTPUT_PORTS: tuple[str, ...] = (
    "cn_ind",
    "height",
)

_PORT_RANK: dict[str, int] = {
    "cn_ind": 2,
    "height": 2,
}


# =============================================================================
# §1  Closures classvar — module-scope numeric closure for crown's geometry.
# =============================================================================
class Closures:
    """Lowered module-scope closure for `crown`."""

    # ---- physical-semantic shape-axis extents (pinned) ----
    NVM: ClassVar[int] = 13         # pft_parameters_var.f90:37
    NPARTS: ClassVar[int] = 8       # constantes_var.f90:161
    NELEMENTS: ClassVar[int] = 1    # constantes_var.f90:185

    # ---- numeric / threshold constants ----
    MIN_STOMATE: ClassVar[float] = 1.0e-8
    ZERO: ClassVar[float] = 0.0
    UN: ClassVar[float] = 1.0
    PI: ClassVar[float] = 3.141592653589793
    UNDEF: ClassVar[float] = -9999.0

    # ---- pipe-model coefficients (jax_composer.py:213-217) ----
    PIPE_DENSITY: ClassVar[float] = 2.0e5
    PIPE_TUNE1: ClassVar[float] = 100.0
    PIPE_TUNE2: ClassVar[float] = 40.0
    PIPE_TUNE3: ClassVar[float] = 0.5
    PIPE_TUNE_EXP_COEFF: ClassVar[float] = 1.6

    # ---- PFT-table arrays (nvm=13 default deployment) ----
    NATURAL: ClassVar[tuple[bool, ...]] = (
        True, True, True, True, True, True, True,
        True, True, True, True, False, False,
    )
    IS_TREE: ClassVar[tuple[bool, ...]] = (
        False, True, True, True, True, True, True,
        True, True, False, False, False, False,
    )
    # MAXDIA — jax_composer.py:256-258.
    MAXDIA: ClassVar[tuple[float, ...]] = (
        -9999.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, -9999.0, -9999.0, -9999.0, -9999.0,
    )


# Pre-broadcast JAX arrays (referenced inside the JIT body).
_IS_TREE_B = jnp.asarray(Closures.IS_TREE, dtype=jnp.bool_)
_NATURAL_B = jnp.asarray(Closures.NATURAL, dtype=jnp.bool_)
_MAXDIA = jnp.asarray(Closures.MAXDIA, dtype=jnp.float64)


# =============================================================================
# §2  Typed pytree I/O — Inputs / Outputs frozen dataclasses, registered as
#     JAX pytrees.
# =============================================================================
@dataclasses.dataclass(frozen=True)
class Inputs:
    """`crown` input port surface (kwargs the JAX body actually consumes)."""

    # --- INTENT(in) (4) ---
    PFTpresent: jax.Array       # (npts, nvm) bool
    ind: jax.Array              # (npts, nvm) f64                — unused by body
    biomass: jax.Array          # (npts, nvm, nparts, nelements) f64 — unused
    woodmass_ind: jax.Array     # (npts, nvm) f64

    # --- INTENT(inout) (2) ---
    veget_cov_max: jax.Array    # (npts, nvm) f64                — body-inactive
    height: jax.Array           # (npts, nvm) f64


@dataclasses.dataclass(frozen=True)
class Outputs:
    """`crown` output port surface — the 2 actually-mutated ports."""

    cn_ind: jax.Array
    height: jax.Array


_INPUT_FIELDS = [f.name for f in dataclasses.fields(Inputs)]
_OUTPUT_FIELDS = [f.name for f in dataclasses.fields(Outputs)]

jax.tree_util.register_dataclass(
    Inputs, data_fields=_INPUT_FIELDS, meta_fields=[],
)
jax.tree_util.register_dataclass(
    Outputs, data_fields=_OUTPUT_FIELDS, meta_fields=[],
)


# =============================================================================
# §3  The operator body — verbatim from jax_composer.py:_crown_full_state
#     (lines 1187-1216), adapted to take typed Inputs and return typed
#     Outputs instead of a full ChainState.
# =============================================================================
def crown(inputs: Inputs, *, probe_id: str = "") -> Outputs:
    """JAX re-implementation of SUBROUTINE crown (probe_chain.F90:1325-1363)."""
    del probe_id  # trace-only; not consumed by the numeric body

    PFTpresent = inputs.PFTpresent
    woodmass_ind = inputs.woodmass_ind
    height = inputs.height

    npts, nvm = woodmass_ind.shape

    C = Closures
    cn_ind = jnp.zeros_like(woodmass_ind)

    safe_wood = jnp.where(woodmass_ind > C.MIN_STOMATE, woodmass_ind, 1.0)
    pipe_base = C.PIPE_DENSITY * C.PI / 4.0 * C.PIPE_TUNE2
    dia = (safe_wood / pipe_base) ** (1.0 / (2.0 + C.PIPE_TUNE3))
    height_tree = C.PIPE_TUNE2 * (dia ** C.PIPE_TUNE3)
    cn_tree = (
        C.PIPE_TUNE1 * jnp.minimum(dia, _MAXDIA[None, :]) ** C.PIPE_TUNE_EXP_COEFF
    )

    live_wood = woodmass_ind > C.MIN_STOMATE
    pft_loop = (jnp.arange(nvm) >= 1)[None, :]
    tree_active = (
        pft_loop & _IS_TREE_B[None, :] & _NATURAL_B[None, :]
        & PFTpresent & live_wood
    )
    grass_active = pft_loop & (~_IS_TREE_B[None, :]) & PFTpresent

    cn_ind = jnp.where(tree_active, cn_tree, cn_ind)
    cn_ind = jnp.where(grass_active, 1.0, cn_ind)
    height = jnp.where(tree_active, height_tree, height)

    return Outputs(cn_ind=cn_ind, height=height)


# --- JIT wrapper. probe_id is trace-only static; no other mode flags. ---
JITTED_OP = jax.jit(
    crown,
    static_argnames=("probe_id",),
)


def _sampler_to_jax_inputs(draw) -> Inputs:
    """Lift a sampler `Inputs` (PortValue ndarrays) into the JAX `Inputs`."""
    def f64(name):
        return jnp.asarray(getattr(draw, name).data, dtype=jnp.float64)

    return Inputs(
        PFTpresent=jnp.asarray(draw.PFTpresent.data, dtype=jnp.bool_),
        ind=f64("ind"),
        biomass=f64("biomass"),
        woodmass_ind=f64("woodmass_ind"),
        veget_cov_max=f64("veget_cov_max"),
        height=f64("height"),
    )


# ---------------------------------------------------------------------------
# Framework shim — the atom callable. Internally re-derives the draw from
# the `(seed, npts, mode_index)` triple via the sibling sampler atom, then
# runs the JIT-compiled JAX op and returns one ndarray per declared output.
# ---------------------------------------------------------------------------
def run(seed: int, npts: int, mode_index: int = 0) -> dict[str, Any]:
    """Atom callable: run the JAX op on one draw, return {port: ndarray}."""
    draw = draw_inputs(seed=int(seed), npts=int(npts), mode_index=int(mode_index))
    op_inputs = _sampler_to_jax_inputs(draw)
    out = JITTED_OP(op_inputs, probe_id=draw.probe_id)
    return {name: np.asarray(getattr(out, name)) for name in OUTPUT_PORTS}
