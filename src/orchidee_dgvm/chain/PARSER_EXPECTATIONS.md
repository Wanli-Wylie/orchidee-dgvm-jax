# Parser expectations for `oracle.py:_parse_stage_sections`

Phase D's `oracle.py` consumes `oracle_chain`'s stdout (the workbench
binary built from `workbench.bundle`) and lands per-stage state
artifacts. This document is the contract that
`_parse_stage_sections(stdout: str) -> dict[str, dict[str, np.ndarray]]`
MUST implement. Wire format on the F90 side is documented in
[`INSTRUMENTATION.md`](INSTRUMENTATION.md); this document is the Python
side.

## §1. Input

```
stdout: str
```

The complete decoded stdout of the `oracle_chain` subprocess. UTF-8;
trailing newline tolerated.

## §2. Output

```
dict[str, dict[str, np.ndarray]]
```

Outer-dict keys (10 entries in declared order):

```
entry
stage_00_fire
stage_01_kill_fire
stage_02_gap
stage_03_kill_gap
stage_04_light
stage_05_kill_light
stage_06_establish
stage_07_crown
stage_08_cover
```

Each value is a dict-of-ndarrays keyed by the 32 ChainState field
names (`shared_state.md` §3 canonical order; same as
INSTRUMENTATION.md §3). Per-field dtypes:

- `PFTpresent`, `senescence`: `bool`
- all other 30 fields: `float64`

Each ndarray has its declared shape per `npts` (see §4).

## §3. Algorithm sketch

```
1. Split stdout on the 11 marker lines `=== ENTRY ===`,
   `=== STAGE 00 fire ===`, ..., `=== STAGE 08 cover ===`, `=== END ===`.
   The text between marker N and marker N+1 is the payload for marker N.
   `=== END ===` carries no payload (verify it is the last marker; if
   absent, raise — see §7).

2. Map markers to dict keys:
     `ENTRY`             -> `entry`
     `STAGE 00 fire`     -> `stage_00_fire`
     `STAGE 01 kill_fire`-> `stage_01_kill_fire`
     ... (lowercase, spaces -> underscores)
     `STAGE 08 cover`    -> `stage_08_cover`

3. For each stage payload, split on '# <field_name>' headers. The 32
   fields MUST appear in canonical order (INSTRUMENTATION.md §3).
   Sub-section payload is the whitespace-separated tokens between
   that header and the next header (or end-of-payload).

4. Per-field parse:
     - If field in {PFTpresent, senescence}:
         tokens -> np.fromstring(' '.join(tokens), sep=' ', dtype=np.int32)
         then arr = arr.reshape(shape, order='F').astype(bool)
     - Else:
         tokens -> np.fromstring(' '.join(tokens), sep=' ', dtype=np.float64)
         then arr = arr.reshape(shape, order='F')

5. Return the nested dict.
```

## §4. Shape table (npts is a parser input)

| Field | Shape | Total flat length |
|-------|-------|-------------------|
| `PFTpresent` | (npts, nvm) | npts*nvm |
| `senescence` | (npts, nvm) | npts*nvm |
| `RIP_time` | (npts, nvm) | npts*nvm |
| `age` | (npts, nvm) | npts*nvm |
| `when_growthinit` | (npts, nvm) | npts*nvm |
| `everywhere` | (npts, nvm) | npts*nvm |
| `cn_ind` | (npts, nvm) | npts*nvm |
| `ind` | (npts, nvm) | npts*nvm |
| `fireindex` | (npts, nvm) | npts*nvm |
| `firelitter` | (npts, nvm) | npts*nvm |
| `biomass` | (npts, nvm, nparts, nelements) | npts*nvm*nparts*nelements |
| `bm_to_litter` | (npts, nvm, nparts, nelements) | npts*nvm*nparts*nelements |
| `leaf_age` | (npts, nvm, nleafages) | npts*nvm*nleafages |
| `leaf_frac` | (npts, nvm, nleafages) | npts*nvm*nleafages |
| `litter` | (npts, nlitt, nvm, nlevs, nelements) | npts*nlitt*nvm*nlevs*nelements |
| `dead_leaves` | (npts, nvm, nlitt) | npts*nvm*nlitt |
| `MatrixA` | (npts, nvm, nbpools, nbpools) | npts*nvm*nbpools*nbpools |
| `veget_cov_max` | (npts, nvm) | npts*nvm |
| `veget_lastlight` | (npts, nvm) | npts*nvm |
| `woodmass_ind` | (npts, nvm) | npts*nvm |
| `co2_to_bm` | (npts, nvm) | npts*nvm |
| `carbon` | (npts, ncarb, nvm) | npts*ncarb*nvm |
| `turnover_daily` | (npts, nvm, nparts, nelements) | npts*nvm*nparts*nelements |
| `resp_hetero` | (npts, nvm) | npts*nvm |
| `resp_hetero_litter` | (npts, nvm) | npts*nvm |
| `resp_hetero_soil` | (npts, nvm) | npts*nvm |
| `resp_maint` | (npts, nvm) | npts*nvm |
| `resp_growth` | (npts, nvm) | npts*nvm |
| `gpp_daily` | (npts, nvm) | npts*nvm |
| `height` | (npts, nvm) | npts*nvm |
| `npp_longterm` | (npts, nvm) | npts*nvm |
| `lai` | (npts, nvm) | npts*nvm |

Dimensional constants are pinned at:

```
nvm=13, nparts=8, nelements=1, nlitt=2, nlevs=2, nleafages=4,
ncarb=3, nbpools=7
```

(`probe_chain.F90:52-60`, mirrored in
`shared_state.md` §1 preamble).

## §5. Reshape order

Every multi-rank reshape uses `order='F'` (Fortran column-major), since
the F90 probe emits arrays in their natural column-major order
(INSTRUMENTATION.md §6).

After reshape, the ndarray is in *Fortran-strided memory* with the
declared logical shape. Element-wise comparison against the JAX side
(C-order) works because both sides reshape to the same logical shape;
the underlying memory layout is irrelevant for `np.allclose` or
element-wise arithmetic.

## §6. Bool dtype recovery

`PFTpresent` and `senescence` are emitted as `INTEGER` 0/1 on the wire
(INSTRUMENTATION.md §4). After parsing as int32, reshape, then cast:

```python
arr = arr.reshape(shape, order='F').astype(bool)
```

The post-reshape ndarray dtype MUST be `bool` (not `int32`) so that
field-by-field equality against the JAX-side bool ndarray holds.

## §7. Error contract

The parser MUST raise an exception (suggest `ValueError` with a
descriptive message) on any of:

1. Fewer than 11 stage markers found, or any of the 10 expected
   non-END markers missing.
2. Marker order disagrees with INSTRUMENTATION.md §1 (e.g., establish
   before light).
3. `=== END ===` absent or not the last marker.
4. A stage section does not contain all 32 expected fields (per
   INSTRUMENTATION.md §3).
5. A field's flat token count is not the expected length for the
   declared shape at the given `npts` (see §4).
6. A token in a bool section is not exactly `0` or `1`.
7. A token in a float64 section cannot be parsed as `np.float64`.

The error message SHOULD include the marker name and field name that
failed.

## §8. Non-failures (parser stays soft)

- Trailing blank lines after `=== END ===`: ignored.
- Whitespace inside payloads: tokenize on whitespace, line boundaries
  irrelevant.
- F90 default line-wrapped output: tokens may span multiple lines per
  `WRITE` (gfortran wraps records >130 cols). The parser MUST tokenize
  on whitespace across line boundaries within a section payload.

## §9. Reference

The parser layout mirrors round-005's `output_capture.py`
(`parse_oracle_output`, `reshape_to_pytree`, `default_dims`) with two
adaptations: per-stage sectioning instead of single-section, and
the canonical 32 ChainState fields instead of 30 fields + 2
diagnostics. The reshape order, bool encoding, and ES23.16 float
format are unchanged.
