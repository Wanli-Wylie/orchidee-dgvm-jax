"""ORCHIDEE PFT-indexed tables — source-of-record from ``constantes_mtc.f90``.

This module is the **canonical source** for ORCHIDEE PFT-indexed
parameter tables (length ``NVM=13``). Every atomic operator and every
chain workbench/oracle that depends on these tables MUST import them
from here. Divergent SAVE-defaults in Fortran probes or hardcoded
Python tuples in oracles are forbidden — they cause silent chain
equivalence failures (see `log/exploration-mode/20260527-NNN.md`).

Provenance: values are extracted verbatim from the ORCHIDEE
source-of-record ``src_parameters/constantes_mtc.f90`` (anyearth monorepo
HEAD ``79e97066f747f84894ecdbcbda0d54f9f7db5d18``) at the default
identity ``pft_to_mtc`` mapping for the 13-PFT ``pft.def``. Cited line
numbers are inline with each array.

Shape conventions:
- length-13 arrays: PFT index 0 (Fortran index 1) is bare soil; indices
  1..8 (Fortran 2..9) are natural trees; 9..10 (Fortran 10..11) are
  natural grasses; 11..12 (Fortran 12..13) are agricultural crops.
- numpy arrays are returned (not tuples) so consumers can do array
  arithmetic / fancy indexing directly.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Shape extents (constantes_var.f90 / pft_parameters_var.f90)
# ---------------------------------------------------------------------------
NVM: int = 13         # pft_parameters_var.f90:37 (default 13)
NLEAFAGES: int = 4    # constantes_var.f90:150
NPARTS: int = 8       # constantes_var.f90:161
NELEMENTS: int = 1    # constantes_var.f90:185

# ---------------------------------------------------------------------------
# Sentinel values used inside PFT tables
# ---------------------------------------------------------------------------
UNDEF: float = -9999.0          # constantes_var.f90:125
ZERO_CELSIUS: float = 273.15    # ZeroCelsius (constantes_var.f90)


# ---------------------------------------------------------------------------
# constantes_mtc.f90:75-77 — leaf_tab_mtc
# Lookup table classifying each MTC by leaf morphology:
#   1 = broadleaf evergreen/deciduous tree, 2 = needleleaf, 3 = grass,
#   4 = bare. is_tree(j) := leaf_tab(j) <= 2.
# ---------------------------------------------------------------------------
LEAF_TAB: np.ndarray = np.array(
    [4, 1, 1, 2, 1, 1, 2, 1, 2, 3, 3, 3, 3], dtype=np.int32,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90:93-95 — natural_mtc
# True for natural PFTs, False for agricultural crops.
# ---------------------------------------------------------------------------
NATURAL: np.ndarray = np.array(
    [True, True, True, True, True, True, True, True, True, True, True,
     False, False], dtype=bool,
)

# ---------------------------------------------------------------------------
# is_tree derived from leaf_tab (pft_parameters.f90:341-343).
# ---------------------------------------------------------------------------
IS_TREE: np.ndarray = (LEAF_TAB <= 2)

# ---------------------------------------------------------------------------
# constantes_mtc.f90:126-128 — sla_mtc  (specific leaf area, m^2 / gC)
# ---------------------------------------------------------------------------
SLA: np.ndarray = np.array(
    [1.5e-2, 1.53e-2, 2.6e-2, 9.26e-3, 2.0e-2, 2.6e-2, 9.26e-3, 2.6e-2,
     1.9e-2, 2.6e-2, 2.6e-2, 2.6e-2, 2.6e-2], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90:401-403 — ext_coeff_mtc  (extinction coefficient, [-])
# All PFTs share the value 0.5.
# ---------------------------------------------------------------------------
EXT_COEFF: np.ndarray = np.full(NVM, 0.5, dtype=np.float64)

# ---------------------------------------------------------------------------
# constantes_mtc.f90:515-517 — pheno_type_mtc
# Phenology type:
#   0 = none (bare), 1 = evergreen, 2 = summergreen,
#   3 = raingreen, 4 = perennial-grass / crop-like
# ---------------------------------------------------------------------------
PHENO_TYPE: np.ndarray = np.array(
    [0, 1, 3, 1, 1, 2, 1, 2, 2, 4, 4, 2, 3], dtype=np.int32,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 residence_time_mtc — characteristic tree residence
# time (years). UNDEF for bare; 0 for grasses/crops.
# ---------------------------------------------------------------------------
RESIDENCE_TIME: np.ndarray = np.array(
    [UNDEF, 30.0, 30.0, 40.0, 40.0, 40.0, 80.0, 80.0, 80.0,
     0.0, 0.0, 0.0, 0.0], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 tmin_crit_mtc — critical minimum temperature (K)
# for cold-induced mortality. UNDEF where not applicable.
# ---------------------------------------------------------------------------
TMIN_CRIT: np.ndarray = np.array(
    [UNDEF,
     ZERO_CELSIUS,
     ZERO_CELSIUS,
     -30.0 + ZERO_CELSIUS,
     -14.0 + ZERO_CELSIUS,
     -30.0 + ZERO_CELSIUS,
     -45.0 + ZERO_CELSIUS,
     -45.0 + ZERO_CELSIUS,
     UNDEF, UNDEF, UNDEF, UNDEF, UNDEF],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 availability_fact_mtc — light competition
# availability factor for natural trees.
# ---------------------------------------------------------------------------
AVAILABILITY_FACT: np.ndarray = np.array(
    [UNDEF, 0.14, 0.14, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05,
     UNDEF, UNDEF, UNDEF, UNDEF], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 migrate_mtc — PFT migration speed (m / yr).
# 0 for bare and agricultural crops; 10000 elsewhere.
# (This is the *baked-in pft-table value*; the establish operator's
# sapling-derivation path also sets migrate via scalar
# ``migrate_tree`` / ``migrate_grass`` — those scalars equal 10000 in
# the source. See `closures/orchidee/establish.py`.)
# ---------------------------------------------------------------------------
MIGRATE: np.ndarray = np.array(
    [0.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0, 10000.0,
     10000.0, 10000.0, 10000.0, 0.0, 0.0], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 maxdia_mtc — critical maximum stem diameter (m)
# for natural trees. UNDEF for non-trees.
# ---------------------------------------------------------------------------
MAXDIA: np.ndarray = np.array(
    [UNDEF, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
     UNDEF, UNDEF, UNDEF, UNDEF], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 height_presc_mtc — prescribed canopy height (m).
# ---------------------------------------------------------------------------
HEIGHT_PRESC: np.ndarray = np.array(
    [0.0, 30.0, 30.0, 20.0, 20.0, 20.0, 18.0, 18.0, 18.0,
     0.9, 0.9, 0.9, 0.9], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90 flam_mtc — flammability coefficient (fire).
# ---------------------------------------------------------------------------
FLAM: np.ndarray = np.array(
    [0.0, 0.15, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
     0.35, 0.35], dtype=np.float64,
)

# ---------------------------------------------------------------------------
# constantes_mtc.f90:478-480 — resist_mtc — fire-resistance fraction
# of biomass surviving a fire pass. All trees at 0.90 source-of-record;
# bare and grasses pass-through. Previously the chain workbench's legacy
# SAVE table had divergent values (0.12, 0.50, 0.12, ...) — corrected in
# commit 584fd41 by sending the source-of-record via stdin override.
# ---------------------------------------------------------------------------
RESIST: np.ndarray = np.array(
    [UNDEF, 0.95, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90,
     0.0, 0.0, 0.0, 0.0], dtype=np.float64,
)
