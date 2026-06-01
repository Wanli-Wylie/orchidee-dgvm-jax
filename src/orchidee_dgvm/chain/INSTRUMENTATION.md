# Workbench instrumentation contract

Wire format emitted on stdout by the workbench's `oracle_chain` binary
(`workbench/build.sh` produces `build/oracle_chain`). Phase D's
`oracle.py` is the canonical consumer of this format; the parser
contract is in [`PARSER_EXPECTATIONS.md`](PARSER_EXPECTATIONS.md). This
document is the F90-side authoring contract — what the F90 probe MUST
write — and is implemented by `SUBROUTINE emit_chain_state` inside
the workbench's `probe_chain.F90`.

The instrumentation implements `shared_state.md` v1.0: 32 ChainState
fields, 9 chain stages, atol=1e-10, rtol=1e-7.

## §1. Marker grammar

Exactly 11 stage markers appear on stdout in this exact order:

| # | Marker line | Source location |
|---|-------------|-----------------|
| 1 | `=== ENTRY ===` | before stage 1, after `lai_local` init in `run_dgvm_chain` |
| 2 | `=== STAGE 00 fire ===` | after `CALL fire(...)` |
| 3 | `=== STAGE 01 kill_fire ===` | after `CALL kill(..., 'fire      ', ...)` |
| 4 | `=== STAGE 02 gap ===` | after `CALL gap(...)` |
| 5 | `=== STAGE 03 kill_gap ===` | after `CALL kill(..., 'gap       ', ...)` |
| 6 | `=== STAGE 04 light ===` | after `CALL light(...)` |
| 7 | `=== STAGE 05 kill_light ===` | after `CALL kill(..., 'light     ', ...)` |
| 8 | `=== STAGE 06 establish ===` | after `CALL establish(...)` |
| 9 | `=== STAGE 07 crown ===` | after `CALL crown(...)` |
| 10 | `=== STAGE 08 cover ===` | after `CALL cover(...)` |
| 11 | `=== END ===` | emitted by `PROGRAM main` after `run_dgvm_chain` returns |

Markers are written via
`WRITE(*,'(A)') '=== ' // TRIM(marker) // ' ==='` so the leading and
trailing `===` are exact and the marker text is space-separated.

The stage names match the 9 entries of
`sampler.CHAIN_STAGES` with the `stage_NN_` index prefixed. The order
matches `run_dgvm_chain`'s leaf CALL sequence (the source order of
ORCHIDEE's `stomate_lpj.f90:716-803`).

`=== END ===` carries no payload and is the end-of-stream sentinel.

## §2. Per-section format

Between each pair of stage markers (and after `=== ENTRY ===` and
`=== STAGE 08 cover ===`), 32 field sections appear in the canonical
order listed in §3. Each section starts with a one-line header:

```
# <field_name>
```

…followed by one or more lines of payload values. Headers are written
via `WRITE(*,'(A)') '# <field_name>'`; payloads are written via a
single `WRITE(*, fmt) array`, where the array is the field value and
`fmt` is `(I2)` for bool fields and `(ES23.16)` for float64 fields.
gfortran wraps long records, so a single multi-rank array typically
spans many lines of one value each (the parser must tokenize on
whitespace, not on line boundaries).

## §3. Canonical field order (32 fields)

Exact order in which `# <field>` sections appear within every stage
section. Matches `shared_state.md` §3 (`output_capture.py:39-72`
SECTION_NAMES_ORDER with the trailing two diagnostics replaced by
`npp_longterm, lai`):

```
PFTpresent
senescence
RIP_time
age
when_growthinit
everywhere
cn_ind
ind
fireindex
firelitter
biomass
bm_to_litter
leaf_age
leaf_frac
litter
dead_leaves
MatrixA
veget_cov_max
veget_lastlight
woodmass_ind
co2_to_bm
carbon
turnover_daily
resp_hetero
resp_hetero_litter
resp_hetero_soil
resp_maint
resp_growth
gpp_daily
height
npp_longterm
lai
```

## §4. Bool encoding

`PFTpresent` and `senescence` are F90 `LOGICAL` in the chain driver's
INTENT(inout) list. On the wire they are encoded as 32-bit integers
`0` / `1` via:

```
WRITE(*, '(I2)') MERGE(1, 0, fld)
```

The parser MUST read these two sections as int32 and cast `.astype(bool)`
after reshaping.

## §5. Numerical precision

All float64 sections are written with `ES23.16` (Fortran scientific,
23 chars wide, 16 digits after decimal point). This carries 17
significant figures, more than enough for IEEE 754 double-precision
round-trip.

Python parses them via `numpy.float64(token)` (or
`np.fromstring(text, sep=' ', dtype=np.float64)`).

## §6. Multi-rank array ordering

Multi-rank arrays are emitted in Fortran column-major order — the
natural order for `WRITE(*, fmt) array` in F90. This is the order
that varies the leftmost index fastest:

For `biomass(npts, nvm, nparts, nelements)`, the wire sequence is
`biomass(1,1,1,1), biomass(2,1,1,1), …, biomass(npts,1,1,1),
biomass(1,2,1,1), …`, i.e., `i` (cell) varies fastest, then `j`
(PFT), then `k` (part), then `l` (element).

The matching Python reshape is `arr.reshape(target_shape, order='F')`.

## §7. End-of-stream

`=== END ===` MUST be the final non-empty marker on stdout. Phase D's
parser uses it to detect a clean run; absence of `=== END ===`
indicates the F90 driver crashed or was killed.

## §8. Disagreement protocol

Per `shared_state.md` §6, the workbench's `build.sh` enforces the
hard / soft disagreement rules. The current workbench (v1.0) emits
the contract verbatim; no `RESIDUAL.md` is bundled. If a future
revision surfaces a soft disagreement, the workbench's `build.sh`
should write `RESIDUAL.md` next to itself inside the extracted
workbench.

## §9. Empirical sanity (smoke run)

A `(npts=2, seed=0, treat_expansion=T, spinup_analytic=F)` smoke run
of the built binary produces the per-stage delta surface:

| Stage transition | Mutated fields (observed) | WRITTEN per `shared_state.md` §2 |
|---|---|---|
| ENTRY → STAGE 00 fire | ind, fireindex, firelitter, biomass, bm_to_litter, litter, dead_leaves | (8) above + MatrixA (only when spinup_analytic=T) |
| STAGE 00 fire → STAGE 01 kill_fire | _value-dependent; nil on this input_ | (14) when kill triggers |
| STAGE 01 kill_fire → STAGE 02 gap | ind, biomass, bm_to_litter | (3) ✓ |
| STAGE 02 gap → STAGE 03 kill_gap | _value-dependent; nil on this input_ | (14) when kill triggers |
| STAGE 03 kill_gap → STAGE 04 light | ind, biomass, bm_to_litter, veget_lastlight | (4) ✓ |
| STAGE 04 light → STAGE 05 kill_light | 12 fields (subset of WRITTEN-14) | (14) ✓ (npp_longterm path inactive in pilot per §5.1) |
| STAGE 05 kill_light → STAGE 06 establish | 9 fields | (9) ✓ |
| STAGE 06 establish → STAGE 07 crown | cn_ind, height | (2) ✓ |
| STAGE 07 crown → STAGE 08 cover | 13 fields (lai unchanged) | (13) ✓ — lai INVARIANT per §5.2 confirmed |

`MatrixA` invariance under `spinup_analytic=.FALSE.` and `lai`
invariance through cover are both confirmed by the smoke run. The
workbench emits `MatrixA` and `lai` at every stage regardless (per
the user-locked decisions: MatrixA is conditionally written, not
absolutely invariant; the 32-field surface is canonical).
