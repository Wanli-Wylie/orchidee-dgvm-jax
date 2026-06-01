"""Oracle wrapper for the ORCHIDEE DGVM-STOMATE chain.

Subprocesses the workbench-built ``oracle_chain`` binary, captures
instrumented per-stage state from stdout, and returns a dict matching
``jax_route.run``'s output shape.

Phase D contract: the chain probe reads a sampler-derived chain-entry
state plus the PFT-table closures and forcing arrays on stdin (format
documented in ``workbench/probe_chain.F90`` PROGRAM main header) and
emits 11 markers on stdout (ENTRY + 9 STAGE + END) per
``INSTRUMENTATION.md``. The parser converts each section to a
``dict[stage_key, dict[field_name, ndarray]]`` per
``PARSER_EXPECTATIONS.md``.
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np

from orchidee_dgvm.pft import pft_tables as _pft_tables

from .sampler import (
    NVM,
    NPARTS,
    NELEMENTS,
    NLITT,
    NLEVS,
    NLEAFAGES,
    NCARB,
    NBPOOLS,
    NBNEIGHB,
    ChainEntryState,
    draw_chain_inputs,
    draw_entry_state,
)


BINARY = Path(__file__).parent / "build" / "oracle_chain"
WORKBENCH_BUNDLE = Path(__file__).parent / "workbench.bundle"
WORKBENCH_DOC = Path(__file__).parent / "WORKBENCH.md"


# ---------------------------------------------------------------------------
# Stage / field tables (canonical per INSTRUMENTATION.md §3 and §1).
# ---------------------------------------------------------------------------

# The 11 stage markers exactly as emitted by the workbench's
# ``emit_chain_state``. Order matters; the parser uses this to detect
# missing / out-of-order markers (PARSER_EXPECTATIONS.md §7).
_MARKERS_IN_ORDER: tuple[str, ...] = (
    "ENTRY",
    "STAGE 00 fire",
    "STAGE 01 kill_fire",
    "STAGE 02 gap",
    "STAGE 03 kill_gap",
    "STAGE 04 light",
    "STAGE 05 kill_light",
    "STAGE 06 establish",
    "STAGE 07 crown",
    "STAGE 08 cover",
    "END",
)

# Mapping marker -> outer-dict key in the parsed result (per
# PARSER_EXPECTATIONS.md §2). ``END`` is a sentinel and gets no key.
_MARKER_TO_KEY: dict[str, str] = {
    "ENTRY": "entry",
    "STAGE 00 fire": "stage_00_fire",
    "STAGE 01 kill_fire": "stage_01_kill_fire",
    "STAGE 02 gap": "stage_02_gap",
    "STAGE 03 kill_gap": "stage_03_kill_gap",
    "STAGE 04 light": "stage_04_light",
    "STAGE 05 kill_light": "stage_05_kill_light",
    "STAGE 06 establish": "stage_06_establish",
    "STAGE 07 crown": "stage_07_crown",
    "STAGE 08 cover": "stage_08_cover",
}

# Canonical per-section field order (32 fields). Must match
# INSTRUMENTATION.md §3 / probe_chain.F90 emit_chain_state.
_FIELDS_IN_ORDER: tuple[str, ...] = (
    "PFTpresent", "senescence", "RIP_time", "age", "when_growthinit",
    "everywhere", "cn_ind", "ind", "fireindex", "firelitter",
    "biomass", "bm_to_litter", "leaf_age", "leaf_frac", "litter",
    "dead_leaves", "MatrixA", "veget_cov_max", "veget_lastlight",
    "woodmass_ind", "co2_to_bm", "carbon", "turnover_daily",
    "resp_hetero", "resp_hetero_litter", "resp_hetero_soil",
    "resp_maint", "resp_growth", "gpp_daily", "height",
    "npp_longterm", "lai",
)
assert len(_FIELDS_IN_ORDER) == 32

# Bool fields on the wire (emitted as INTEGER 0/1 via MERGE; cast back
# to bool after reshape per INSTRUMENTATION.md §4).
_BOOL_FIELDS: frozenset[str] = frozenset({"PFTpresent", "senescence"})


def _field_shapes(npts: int) -> dict[str, tuple[int, ...]]:
    """Declared per-field ndarray shapes at the given ``npts``.

    Matches PARSER_EXPECTATIONS.md §4 / shared_state.md §1.
    """
    p = int(npts)
    return {
        "PFTpresent": (p, NVM),
        "senescence": (p, NVM),
        "RIP_time": (p, NVM),
        "age": (p, NVM),
        "when_growthinit": (p, NVM),
        "everywhere": (p, NVM),
        "cn_ind": (p, NVM),
        "ind": (p, NVM),
        "fireindex": (p, NVM),
        "firelitter": (p, NVM),
        "biomass": (p, NVM, NPARTS, NELEMENTS),
        "bm_to_litter": (p, NVM, NPARTS, NELEMENTS),
        "leaf_age": (p, NVM, NLEAFAGES),
        "leaf_frac": (p, NVM, NLEAFAGES),
        "litter": (p, NLITT, NVM, NLEVS, NELEMENTS),
        "dead_leaves": (p, NVM, NLITT),
        "MatrixA": (p, NVM, NBPOOLS, NBPOOLS),
        "veget_cov_max": (p, NVM),
        "veget_lastlight": (p, NVM),
        "woodmass_ind": (p, NVM),
        "co2_to_bm": (p, NVM),
        "carbon": (p, NCARB, NVM),
        "turnover_daily": (p, NVM, NPARTS, NELEMENTS),
        "resp_hetero": (p, NVM),
        "resp_hetero_litter": (p, NVM),
        "resp_hetero_soil": (p, NVM),
        "resp_maint": (p, NVM),
        "resp_growth": (p, NVM),
        "gpp_daily": (p, NVM),
        "height": (p, NVM),
        "npp_longterm": (p, NVM),
        "lai": (p, NVM),
    }


# ---------------------------------------------------------------------------
# PFT-table closures — sourced from ``orchidee_dgvm.pft.pft_tables``, the
# canonical source for ORCHIDEE PFT-indexed tables. Atomic operators and
# the chain workbench import from the same module, so the two systems agree
# on closures.
#
# These arrays are sent to the workbench via stdin (per the workbench's
# ``probe_chain.F90`` READ sequence at lines 2177-2204). The workbench
# already has SAVE defaults at compile time, but the stdin overrides take
# precedence and ensure the chain matches the per-atom equivalence numbers.
# Previously oracle.py inlined these values; centralizing here is part of
# the establish closure-rollout (see WORKBENCH.md "Establish closure
# rollout" section).
# ---------------------------------------------------------------------------

_PFT_NATURAL = _pft_tables.NATURAL
_PFT_IS_TREE = _pft_tables.IS_TREE
_PFT_SLA = _pft_tables.SLA
_PFT_EXT_COEFF = _pft_tables.EXT_COEFF
_PFT_RESIDENCE_TIME = _pft_tables.RESIDENCE_TIME
_PFT_TMIN_CRIT = _pft_tables.TMIN_CRIT
_PFT_LEAF_TAB = _pft_tables.LEAF_TAB
_PFT_PHENO_TYPE = _pft_tables.PHENO_TYPE
_PFT_AVAILABILITY_FACT = _pft_tables.AVAILABILITY_FACT
_PFT_MIGRATE = _pft_tables.MIGRATE
_PFT_MAXDIA = _pft_tables.MAXDIA
_PFT_HEIGHT_PRESC = _pft_tables.HEIGHT_PRESC
_PFT_FLAM = _pft_tables.FLAM
_PFT_RESIST = _pft_tables.RESIST


# ---------------------------------------------------------------------------
# Chain-input (boundary forcing) defaults — values that round-005's
# generator.py drew. We re-derive them from the same per-seed RNG state
# used by ``draw_entry_state`` so the chain has a deterministic full
# input surface even though only the entry state is sampler-authored
# (per shared_state.md §1.2 the boundary forcings are not state).
# ---------------------------------------------------------------------------

# Canonical `draw_chain_inputs(seed, npts)` lives in
# `orchidee_dgvm.chain.sampler` and is imported above. Do not
# redefine here — the integration test fails when the JAX route and the
# Fortran probe derive forcings independently.


# ---------------------------------------------------------------------------
# Wire-encode helpers (Fortran list-directed READ; column-major flatten).
# ---------------------------------------------------------------------------

def _fmt_real(arr: np.ndarray) -> str:
    """Format an ndarray as whitespace-separated ES23.16 floats, F-order."""
    flat = np.asarray(arr, dtype=np.float64).ravel(order="F")
    return " ".join(f"{x: .16e}" for x in flat)


def _fmt_int(arr: np.ndarray) -> str:
    flat = np.asarray(arr, dtype=np.int32).ravel(order="F")
    return " ".join(f"{int(x):d}" for x in flat)


def _fmt_logical(arr: np.ndarray) -> str:
    """Fortran list-directed READ accepts ``T``/``F`` for LOGICAL."""
    flat = np.asarray(arr, dtype=bool).ravel(order="F")
    return " ".join("T" if bool(x) else "F" for x in flat)


def _fmt_scalar_real(x: float) -> str:
    return f"{float(x): .16e}"


def _fmt_scalar_int(x: int) -> str:
    return f"{int(x):d}"


def _fmt_scalar_logical(x: bool) -> str:
    return "T" if bool(x) else "F"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run(
    seed: int,
    npts: int,
    treat_expansion: bool = True,
) -> dict[str, Any]:
    """Subprocess the chain oracle; parse per-stage state from stdout.

    Returns the same dict shape as ``jax_route.run``::

        {
            "entry":               dict_of_ndarrays,
            "stage_00_fire":       dict_of_ndarrays,
            "stage_01_kill_fire":  dict_of_ndarrays,
            ...
            "stage_08_cover":      dict_of_ndarrays,
        }

    enabling per-stage per-field differential comparison via
    ``framework.analysis``.
    """
    if not BINARY.exists():
        if not WORKBENCH_BUNDLE.exists():
            raise FileNotFoundError(
                f"Oracle binary is missing and workbench.bundle is not "
                f"committed yet. See {WORKBENCH_DOC} for the workbench "
                f"construction recipe."
            )
        raise FileNotFoundError(
            f"Oracle binary not built. Extract the workbench bundle and "
            f"build it:\n"
            f"  cd {Path(__file__).parent}\n"
            f"  git clone workbench.bundle workbench/\n"
            f"  cd workbench && bash build.sh\n"
            f"The build should produce {BINARY}."
        )

    entry = draw_entry_state(
        seed=int(seed), npts=int(npts), treat_expansion=bool(treat_expansion),
    )
    stdin_text = _encode_entry_to_stdin(entry, bool(treat_expansion), int(seed))

    proc = subprocess.run(
        [str(BINARY)],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"oracle_chain exit {proc.returncode}:\n"
            f"--- stderr ---\n{proc.stderr}\n"
            f"--- last stdout ---\n{proc.stdout[-2000:]}"
        )

    parsed = _parse_stage_sections(proc.stdout, npts=int(npts))
    return parsed


# ---------------------------------------------------------------------------
# Internal plumbing
# ---------------------------------------------------------------------------

def _encode_entry_to_stdin(
    entry: ChainEntryState,
    treat_expansion: bool,
    seed: int,
) -> str:
    """Wire-encode the chain-entry state for the workbench's stdin.

    The wire format is dictated by ``workbench/probe_chain.F90``'s
    PROGRAM main READ sequence (header comments at lines 1972-2046,
    READ statements at lines 2157-2339):

      1. npts                                            (INTEGER)
      2. dt, one_year                                    (2x REAL)
      3. ok_dgvm, lpj_gap_const_mort, ok_herbivores,
         disable_fire, spinup_analytic, treat_expansion  (6x LOGICAL)
      4-17. PFT-table overrides (14 lines, length-nvm each)
      18-36. INTENT(in) per-cell arrays (19 lines; sizes per F90 header)
      37-66. INTENT(inout) chain-state arrays (30 lines; canonical
            order matches probe_chain.F90 ALLOCATE / READ sequence;
            PFTpresent / senescence are LOGICAL T/F, all others REAL).

    All multi-rank arrays are emitted in Fortran column-major order
    (``np.ndarray.ravel(order='F')``); Fortran's list-directed READ
    populates an array in column-major (declared) order from a
    whitespace-separated token stream regardless of line layout.
    """
    npts = int(entry.npts)
    buf = StringIO()

    # ---- scalars & mode flags (lines 2157-2174) ----
    buf.write(f"{npts}\n")
    # dt, one_year — pilot defaults from contract.md / generator.py.
    buf.write(f"{_fmt_scalar_real(1.0)} {_fmt_scalar_real(365.0)}\n")
    # 6 mode flags in stdin order: ok_dgvm, lpj_gap_const_mort,
    # ok_herbivores, disable_fire, spinup_analytic, treat_expansion.
    mode_flags = [
        True,   # ok_dgvm — DGVM pilot
        False,  # lpj_gap_const_mort
        False,  # ok_herbivores
        False,  # disable_fire
        False,  # spinup_analytic
        bool(treat_expansion),
    ]
    buf.write(" ".join(_fmt_scalar_logical(f) for f in mode_flags) + "\n")

    # ---- PFT-table overrides (14 lines, length nvm each) ----
    buf.write(_fmt_logical(_PFT_NATURAL) + "\n")
    buf.write(_fmt_logical(_PFT_IS_TREE) + "\n")
    buf.write(_fmt_real(_PFT_SLA) + "\n")
    buf.write(_fmt_real(_PFT_EXT_COEFF) + "\n")
    buf.write(_fmt_real(_PFT_RESIDENCE_TIME) + "\n")
    buf.write(_fmt_real(_PFT_TMIN_CRIT) + "\n")
    buf.write(_fmt_int(_PFT_LEAF_TAB) + "\n")
    buf.write(_fmt_int(_PFT_PHENO_TYPE) + "\n")
    buf.write(_fmt_real(_PFT_AVAILABILITY_FACT) + "\n")
    buf.write(_fmt_real(_PFT_MIGRATE) + "\n")
    buf.write(_fmt_real(_PFT_MAXDIA) + "\n")
    buf.write(_fmt_real(_PFT_HEIGHT_PRESC) + "\n")
    buf.write(_fmt_real(_PFT_FLAM) + "\n")
    buf.write(_fmt_real(_PFT_RESIST) + "\n")

    # ---- INTENT(in) per-cell arrays (19 lines) ----
    inputs = draw_chain_inputs(seed=seed, npts=npts)
    buf.write(_fmt_real(inputs["litterpart"]) + "\n")
    buf.write(_fmt_real(inputs["litterhum_daily"]) + "\n")
    buf.write(_fmt_real(inputs["t2m_daily"]) + "\n")
    buf.write(_fmt_real(inputs["t2m_min_daily"]) + "\n")
    buf.write(_fmt_real(inputs["Tmin_spring_time"]) + "\n")
    buf.write(_fmt_real(inputs["lignin_struc"]) + "\n")
    buf.write(_fmt_real(inputs["turnover_longterm"]) + "\n")
    buf.write(_fmt_real(inputs["lm_lastyearmax"]) + "\n")
    buf.write(_fmt_real(entry.npp_longterm) + "\n")  # also INTENT(in) for chain entry
    buf.write(_fmt_int(inputs["neighbours"]) + "\n")
    buf.write(_fmt_real(inputs["resolution"]) + "\n")
    buf.write(_fmt_logical(inputs["need_adjacent"]) + "\n")
    buf.write(_fmt_real(inputs["herbivores"]) + "\n")
    buf.write(_fmt_real(inputs["precip_annual"]) + "\n")
    buf.write(_fmt_real(inputs["gdd0"]) + "\n")
    buf.write(_fmt_real(inputs["avail_tree"]) + "\n")
    buf.write(_fmt_real(inputs["avail_grass"]) + "\n")
    buf.write(_fmt_real(inputs["regenerate"]) + "\n")
    buf.write(_fmt_real(inputs["maxfpc_lastyear"]) + "\n")
    buf.write(_fmt_real(inputs["fpc_max"]) + "\n")
    buf.write(_fmt_real(entry.lai) + "\n")  # lai_in (INTENT(in) for chain entry)

    # ---- INTENT(inout) chain-state arrays (30 lines) ----
    # Order matches probe_chain.F90:2280-2339 READ sequence (which
    # itself matches run_dgvm_chain's INTENT(inout) argument list).
    buf.write(_fmt_logical(entry.PFTpresent) + "\n")
    buf.write(_fmt_logical(entry.senescence) + "\n")
    buf.write(_fmt_real(entry.RIP_time) + "\n")
    buf.write(_fmt_real(entry.age) + "\n")
    buf.write(_fmt_real(entry.when_growthinit) + "\n")
    buf.write(_fmt_real(entry.everywhere) + "\n")
    buf.write(_fmt_real(entry.cn_ind) + "\n")
    buf.write(_fmt_real(entry.ind) + "\n")
    buf.write(_fmt_real(entry.fireindex) + "\n")
    buf.write(_fmt_real(entry.firelitter) + "\n")
    buf.write(_fmt_real(entry.biomass) + "\n")
    buf.write(_fmt_real(entry.bm_to_litter) + "\n")
    buf.write(_fmt_real(entry.leaf_age) + "\n")
    buf.write(_fmt_real(entry.leaf_frac) + "\n")
    buf.write(_fmt_real(entry.litter) + "\n")
    buf.write(_fmt_real(entry.dead_leaves) + "\n")
    buf.write(_fmt_real(entry.MatrixA) + "\n")
    buf.write(_fmt_real(entry.veget_cov_max) + "\n")
    buf.write(_fmt_real(entry.veget_lastlight) + "\n")
    buf.write(_fmt_real(entry.woodmass_ind) + "\n")
    buf.write(_fmt_real(entry.co2_to_bm) + "\n")
    buf.write(_fmt_real(entry.carbon) + "\n")
    buf.write(_fmt_real(entry.turnover_daily) + "\n")
    buf.write(_fmt_real(entry.resp_hetero) + "\n")
    buf.write(_fmt_real(entry.resp_hetero_litter) + "\n")
    buf.write(_fmt_real(entry.resp_hetero_soil) + "\n")
    buf.write(_fmt_real(entry.resp_maint) + "\n")
    buf.write(_fmt_real(entry.resp_growth) + "\n")
    buf.write(_fmt_real(entry.gpp_daily) + "\n")
    buf.write(_fmt_real(entry.height) + "\n")

    return buf.getvalue()


# Pre-compiled marker regex. Each marker line is exactly
# ``=== <text> ===`` per INSTRUMENTATION.md §1.
_MARKER_RE = re.compile(r"^===\s+(.+?)\s+===$")


def _parse_stage_sections(
    stdout: str,
    npts: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Parse marker-delimited per-stage state from oracle stdout.

    Per PARSER_EXPECTATIONS.md §3 algorithm sketch:
      1. Split on the 11 stage markers; map ENTRY+STAGE NN to dict keys.
      2. Within each stage payload, split on ``# <field_name>``.
      3. Parse tokens per dtype (int32 for bool fields, float64 else),
         reshape with ``order='F'``, cast bool back to bool.

    Raises ``ValueError`` on contract violations (missing markers, wrong
    order, wrong token counts, etc.).
    """
    # ---- pass 1: collect (marker_text, body_tokens_string) pairs ----
    lines = stdout.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_marker: str | None = None
    current_body: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        m = _MARKER_RE.match(stripped)
        if m:
            if current_marker is not None:
                sections.append((current_marker, current_body))
            current_marker = m.group(1).strip()
            current_body = []
        else:
            if current_marker is not None:
                current_body.append(line)
    if current_marker is not None:
        sections.append((current_marker, current_body))

    # ---- pass 2: verify markers ----
    seen_markers = [m for (m, _) in sections]
    if seen_markers != list(_MARKERS_IN_ORDER):
        raise ValueError(
            "oracle stdout marker sequence mismatch.\n"
            f"  expected: {list(_MARKERS_IN_ORDER)}\n"
            f"  observed: {seen_markers}"
        )
    if seen_markers[-1] != "END":
        raise ValueError(
            "oracle stdout missing '=== END ===' sentinel; "
            "the chain probe likely crashed."
        )

    # ---- pass 3: parse each payload ----
    shapes = _field_shapes(npts)
    result: dict[str, dict[str, np.ndarray]] = {}
    for marker, body in sections:
        if marker == "END":
            # END carries no payload; absence already verified.
            continue
        key = _MARKER_TO_KEY[marker]
        result[key] = _parse_one_stage_body(marker, body, shapes)

    return result


def _parse_one_stage_body(
    marker: str,
    body_lines: list[str],
    shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    """Split a stage body into 32 field sections; parse each per dtype."""
    # Field-header regex: '^# <name>$' (whitespace tolerated).
    field_re = re.compile(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")

    field_tokens: dict[str, list[str]] = {}
    current_field: str | None = None
    for raw in body_lines:
        line = raw.strip()
        if not line:
            continue
        m = field_re.match(line)
        if m:
            current_field = m.group(1)
            field_tokens.setdefault(current_field, [])
        else:
            if current_field is None:
                # Pre-first-field garbage (should not happen).
                continue
            field_tokens[current_field].extend(line.split())

    # Verify field set + order.
    seen_fields = list(field_tokens.keys())
    if seen_fields != list(_FIELDS_IN_ORDER):
        missing = [f for f in _FIELDS_IN_ORDER if f not in field_tokens]
        extra = [f for f in seen_fields if f not in _FIELDS_IN_ORDER]
        raise ValueError(
            f"stage '{marker}': field section mismatch.\n"
            f"  expected order: {list(_FIELDS_IN_ORDER)}\n"
            f"  observed order: {seen_fields}\n"
            f"  missing: {missing}\n"
            f"  extra:   {extra}"
        )

    out: dict[str, np.ndarray] = {}
    for field in _FIELDS_IN_ORDER:
        tokens = field_tokens[field]
        shape = shapes[field]
        expected_count = int(np.prod(shape))
        if len(tokens) != expected_count:
            raise ValueError(
                f"stage '{marker}', field '{field}': got {len(tokens)} "
                f"tokens; expected {expected_count} for shape {shape}."
            )
        joined = " ".join(tokens)
        try:
            if field in _BOOL_FIELDS:
                arr_int = np.fromstring(joined, sep=" ", dtype=np.int32)
                if arr_int.size != expected_count:
                    raise ValueError(
                        f"stage '{marker}', field '{field}': "
                        f"np.fromstring parsed {arr_int.size} ints; "
                        f"expected {expected_count}."
                    )
                # Per INSTRUMENTATION.md §4, tokens MUST be exactly 0/1.
                bad = np.where((arr_int != 0) & (arr_int != 1))[0]
                if bad.size:
                    raise ValueError(
                        f"stage '{marker}', field '{field}': "
                        f"non-{{0,1}} token at flat index {int(bad[0])}: "
                        f"{int(arr_int[bad[0]])}"
                    )
                out[field] = arr_int.reshape(shape, order="F").astype(bool)
            else:
                arr_f = np.fromstring(joined, sep=" ", dtype=np.float64)
                if arr_f.size != expected_count:
                    raise ValueError(
                        f"stage '{marker}', field '{field}': "
                        f"np.fromstring parsed {arr_f.size} floats; "
                        f"expected {expected_count}."
                    )
                out[field] = arr_f.reshape(shape, order="F")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"stage '{marker}', field '{field}': parse failure: {exc}"
            ) from exc

    return out
