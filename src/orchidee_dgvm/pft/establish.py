"""ORCHIDEE establish-operator closures — source-of-record from
``constantes_var.f90`` (scalar tuning constants) and the
``stomate_data.f90:252-365`` derivation arithmetic for ``bm_sapl``,
``migrate``, and ``maxdia``.

This module is the **canonical source** for the establish-specific
numeric closure shared between the atomic establish JAX leaf
(``atoms/orchidee/establish/jax_op.py``), the atomic establish Fortran
probe (``atoms/orchidee/establish/source/probe_establish.F90``), and the
chain workbench's establish stage (``workbench/probe_chain.F90``). The
chain oracle for the DGVM-STOMATE chain imports the same values so the
two systems agree on closures (otherwise stage 06 ``leaf_frac`` diverges,
see ``log/exploration-mode/20260527-NNN.md``).

Provenance: per-row citations point at
``src_parameters/constantes_var.f90`` (numeric constants) and
``src_stomate/stomate_data.f90:252-365`` (the sapling-table derivation
arithmetic), ORCHIDEE source-of-record at anyearth monorepo commit
``79e97066f747f84894ecdbcbda0d54f9f7db5d18``.
"""

from __future__ import annotations

import numpy as np

from .pft_tables import (
    IS_TREE,
    NATURAL,
    NPARTS,
    NVM,
    PHENO_TYPE,
    SLA,
)

# ---------------------------------------------------------------------------
# Biomass-compartment indices (0-based; Fortran 1-based at
# constantes_var.f90:153-186).
# ---------------------------------------------------------------------------
ILEAF: int = 0
ISAPABOVE: int = 1
ISAPBELOW: int = 2
IHEARTABOVE: int = 3
IHEARTBELOW: int = 4
IROOT: int = 5
IFRUIT: int = 6
ICARBRES: int = 7
ICARBON: int = 0          # constantes_var.f90:186

# ---------------------------------------------------------------------------
# Numerical / physical constants (constantes_var.f90 + time.f90).
# ---------------------------------------------------------------------------
MIN_STOMATE: float = 1.0e-8                  # constantes_var.f90:130
PI: float = 3.141592653589793238             # constantes_var.f90:216
EULER: float = 2.71828182845904523           # constantes_var.f90:217
ZERO: float = 0.0                            # constantes_var.f90:218
UN: float = 1.0                              # constantes_var.f90:220
VAL_EXP: float = 999999.0                    # constantes_var.f90:123
MIN_COVER: float = 0.05                      # constantes_var.f90:743
UNDEF: float = -9999.0                       # constantes_var.f90:125
ONE_YEAR: float = 365.0                      # time.f90:77/154

# ---------------------------------------------------------------------------
# Establishment constants (constantes_var.f90 lines as marked).
# ---------------------------------------------------------------------------
ESTAB_MAX_TREE: float = 0.12                 # constantes_var.f90:682
ESTAB_MAX_GRASS: float = 0.12                # constantes_var.f90:684
ESTABLISH_SCAL_FACT: float = 5.0             # constantes_var.f90:689
MAX_TREE_COVERAGE: float = 0.98              # constantes_var.f90:691
IND_0_ESTAB: float = 0.2                     # constantes_var.f90:693
PRECIP_CRIT: float = 100.0                   # constantes_var.f90:836
GDD_CRIT_ESTAB: float = 150.0                # constantes_var.f90:838
REGENERATE_CRIT: float = 1.0 / EULER         # stomate_data.f90:68

# ---------------------------------------------------------------------------
# Pipe-model constants (constantes_var.f90).
# ---------------------------------------------------------------------------
PIPE_TUNE1: float = 100.0                    # constantes_var.f90:819
PIPE_TUNE2: float = 40.0                     # constantes_var.f90:821
PIPE_TUNE3: float = 0.5                      # constantes_var.f90:823
PIPE_TUNE4: float = 0.3                      # constantes_var.f90:825
PIPE_DENSITY: float = 2.0e5                  # constantes_var.f90:827
PIPE_TUNE_EXP_COEFF: float = 1.6             # constantes_var.f90:831
PIPE_K1: float = 8.0e3                       # constantes_var.f90:829

# ---------------------------------------------------------------------------
# Sapling-table derivation inputs (constantes_var.f90).
# ---------------------------------------------------------------------------
ALPHA_TREE: float = 1.0                      # constantes_var.f90:847
ALPHA_GRASS: float = 0.5                     # constantes_var.f90:845
MASS_RATIO_HEART_SAP: float = 3.0            # constantes_var.f90:849
BM_SAPL_CARBRES: float = 5.0                 # constantes_var.f90:879
BM_SAPL_SAPABOVE: float = 0.5                # constantes_var.f90:881
BM_SAPL_HEARTABOVE: float = 2.0              # constantes_var.f90:883
BM_SAPL_HEARTBELOW: float = 2.0              # constantes_var.f90:885
INIT_SAPL_MASS_LEAF_NAT: float = 0.1         # constantes_var.f90:887
INIT_SAPL_MASS_LEAF_AGRI: float = 1.0        # constantes_var.f90:889
INIT_SAPL_MASS_CARBRES: float = 5.0          # constantes_var.f90:891
INIT_SAPL_MASS_ROOT: float = 0.1             # constantes_var.f90:893
INIT_SAPL_MASS_FRUIT: float = 0.3            # constantes_var.f90:895
CN_SAPL_INIT: float = 0.5                    # constantes_var.f90:897
MIGRATE_TREE: float = 10.0 * 1.0e3           # constantes_var.f90:899
MIGRATE_GRASS: float = 10.0 * 1.0e3          # constantes_var.f90:901
DIA_COEFF: tuple[float, float] = (4.0, 0.5)  # constantes_var.f90:907
MAXDIA_COEFF: tuple[float, float] = (100.0, 0.01)  # constantes_var.f90:909
BM_SAPL_LEAF: tuple[float, float, float, float] = (4.0, 4.0, 0.8, 5.0)
"""constantes_var.f90:911 — coefficients in the sapling-leaf derivation."""


def derive_sapling_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive (bm_sapl, migrate, maxdia) from the source-of-record arithmetic.

    Verbatim translation of ``stomate_data.f90:252-365``. Returns:

    - ``bm_sapl``: shape ``(NVM, NPARTS)`` float64, sapling biomass per
      PFT × biomass-compartment (carbon-only; matches the
      ``bm_sapl(:,:,icarbon)`` slice the establish operator reads).
    - ``migrate``: shape ``(NVM,)`` float64, m/yr.
    - ``maxdia``: shape ``(NVM,)`` float64, m.

    Pure-Python over module-scope constants; not jit-traced. Bake the
    result once at module-load time and cache in module globals for
    downstream import.
    """
    bm_sapl = np.zeros((NVM, NPARTS), dtype=np.float64)
    migrate = np.zeros(NVM, dtype=np.float64)
    maxdia = np.zeros(NVM, dtype=np.float64)

    for j in range(NVM):
        if IS_TREE[j]:
            alpha = ALPHA_TREE
            bm_sapl[j, ILEAF] = (
                (BM_SAPL_LEAF[0] * PIPE_TUNE1
                 * (MASS_RATIO_HEART_SAP * BM_SAPL_LEAF[1] * SLA[j]
                    / (PI * PIPE_K1)) ** BM_SAPL_LEAF[2])
                / SLA[j]) ** BM_SAPL_LEAF[3]
            if PHENO_TYPE[j] != 1:
                bm_sapl[j, ICARBRES] = BM_SAPL_CARBRES * bm_sapl[j, ILEAF]
            else:
                bm_sapl[j, ICARBRES] = ZERO
            csa_sap = bm_sapl[j, ILEAF] / (PIPE_K1 / SLA[j])
            dia = (MASS_RATIO_HEART_SAP * csa_sap * DIA_COEFF[0]
                   / PI) ** DIA_COEFF[1]
            bm_sapl[j, ISAPABOVE] = (
                BM_SAPL_SAPABOVE * PIPE_DENSITY * csa_sap
                * PIPE_TUNE2 * dia ** PIPE_TUNE3)
            bm_sapl[j, ISAPBELOW] = bm_sapl[j, ISAPABOVE]
            bm_sapl[j, IHEARTABOVE] = BM_SAPL_HEARTABOVE * bm_sapl[j, ISAPABOVE]
            bm_sapl[j, IHEARTBELOW] = BM_SAPL_HEARTBELOW * bm_sapl[j, ISAPBELOW]
        else:
            alpha = ALPHA_GRASS
            if NATURAL[j]:
                bm_sapl[j, ILEAF] = INIT_SAPL_MASS_LEAF_NAT / SLA[j]
            else:
                bm_sapl[j, ILEAF] = INIT_SAPL_MASS_LEAF_AGRI / SLA[j]
            bm_sapl[j, ICARBRES] = INIT_SAPL_MASS_CARBRES * bm_sapl[j, ILEAF]
            bm_sapl[j, ISAPABOVE] = ZERO
            bm_sapl[j, ISAPBELOW] = ZERO
            bm_sapl[j, IHEARTABOVE] = ZERO
            bm_sapl[j, IHEARTBELOW] = ZERO
        bm_sapl[j, IROOT] = (
            INIT_SAPL_MASS_ROOT * (1.0 / alpha) * bm_sapl[j, ILEAF])
        bm_sapl[j, IFRUIT] = INIT_SAPL_MASS_FRUIT * bm_sapl[j, ILEAF]
        migrate[j] = MIGRATE_TREE if IS_TREE[j] else MIGRATE_GRASS
        if IS_TREE[j]:
            maxdia[j] = ((PIPE_TUNE4
                          / ((PIPE_TUNE2 * PIPE_TUNE3)
                             / (MAXDIA_COEFF[0] ** PIPE_TUNE3)))
                         ** (UN / (PIPE_TUNE3 - UN))) * MAXDIA_COEFF[1]
        else:
            maxdia[j] = UNDEF
    return bm_sapl, migrate, maxdia


# ---------------------------------------------------------------------------
# Baked tables — derive once at module-load. Consumers import the
# baked arrays (not the function), so the derivation arithmetic runs
# exactly once per Python process.
# ---------------------------------------------------------------------------
BM_SAPL: np.ndarray
MIGRATE_DERIVED: np.ndarray
MAXDIA_DERIVED: np.ndarray
BM_SAPL, MIGRATE_DERIVED, MAXDIA_DERIVED = derive_sapling_tables()
