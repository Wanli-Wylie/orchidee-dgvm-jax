"""Acceleration / performance analysis over landed benchmark artifacts.

Stateless functions (per ``framework/docs/analysis.md``) that read the JSON
timing records landed by the chain acceleration Executions
(``orchidee-dgvm-stomate-chain-accel-ratio`` and ``-accel-scaling``) and turn
them into the figures the refactoring-performance-measurement research says are
defensible:

  * **Speedup ratio with a confidence interval** (memo 01 §3): per
    ``(seed, npts, treat_expansion)`` point, ``T_fortran / T_jax`` computed from
    the two arms' median, with a *bootstrap CI on the ratio* resampled from the
    landed per-rep sample vectors. "If the ratio CI contains 1.0, no speedup was
    demonstrated."
  * **Geometric mean across the suite** (memo 01 §4): the reference-invariant
    way to summarise a set of normalised speedups.
  * **Throughput / scaling curve** (memo 02 §2/§5/§6): per-``npts`` latency and
    ``cells/s``; the small sizes expose the overhead-bound regime, the large
    sizes the saturated regime.
  * **Correctness gate, reported as a SEPARATE verdict** (memo 04 §5): speed is
    only admissible alongside a passed differential-equivalence check. The gate
    reuses ``framework.analysis`` over the existing equivalence Run; tolerance is
    an ARGUMENT here, never a schema field.

Tolerance, aggregation policy, the bootstrap count and RNG seed are all
arguments. Nothing here mutates a Run or writes status back into ``run.json``;
the only side effect is the summary file a caller explicitly asks ``report`` to
write (mirroring ``geomap.render_forward_maps`` writing PNGs).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from orchidee_dgvm.framework import analysis as fa
from orchidee_dgvm.framework.analysis import load_artifact
from orchidee_dgvm.framework.schemas import Run

# Repo float64 tolerance convention (CLAUDE.md); both are ARGUMENTS, defaulted.
_ATOL_F64 = 1e-10
_RTOL_F64 = 1e-8

# Chain stage keys landed by the equivalence Execution (entry + 9 stages).
_STAGE_KEYS: tuple[str, ...] = (
    "entry",
    "stage_00_fire",
    "stage_01_kill_fire",
    "stage_02_gap",
    "stage_03_kill_gap",
    "stage_04_light",
    "stage_05_kill_light",
    "stage_06_establish",
    "stage_07_crown",
    "stage_08_cover",
)


# --------------------------------------------------------------------------
# Loading landed timing records
# --------------------------------------------------------------------------


def load_timings(
    run: Run,
    execution: str,
    step: str,
    *,
    output: str = "timing",
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return ``[(param_point, timing_dict), ...]`` for every successful record.

    Reads the JSON ``output`` artifact of each ``(execution, step)`` StepRecord.
    """
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in run.step_records:
        if rec.execution != execution or rec.step != step or rec.error is not None:
            continue
        if output not in rec.artifact_paths:
            continue
        timing = load_artifact(run.run_dir, rec.artifact_paths[output], "json")
        out.append((dict(rec.param_point), timing))
    return out


def _point_key(point: dict[str, Any]) -> str:
    return json.dumps(point, sort_keys=True, default=str)


# --------------------------------------------------------------------------
# Speedup ratio (ratio regime)
# --------------------------------------------------------------------------


def bootstrap_ratio_ci(
    baseline_samples: list[float],
    candidate_samples: list[float],
    *,
    n_boot: int = 10000,
    ci: float = 0.95,
    rng_seed: int = 12345,
    statistic: str = "median",
) -> dict[str, float]:
    """Bootstrap CI for ``baseline/candidate`` (i.e. speedup of candidate).

    Resamples each arm with replacement ``n_boot`` times, recomputes the chosen
    ``statistic`` (``median`` or ``min``) per arm, and returns the percentile CI
    of the per-resample ratio (memo 01 §3: a ratio-with-interval is the right
    object for a refactor; min is reported elsewhere as intrinsic cost, not the
    significance basis). Reproducible via ``rng_seed``.
    """
    b = np.asarray(baseline_samples, dtype=float)
    c = np.asarray(candidate_samples, dtype=float)
    if b.size == 0 or c.size == 0:
        return {"ratio": float("nan"), "lo": float("nan"), "hi": float("nan")}

    rng = np.random.default_rng(rng_seed)
    stat = (lambda a: np.median(a)) if statistic == "median" else (lambda a: np.min(a))

    point_ratio = float(stat(b) / stat(c)) if stat(c) > 0 else float("inf")

    bi = rng.integers(0, b.size, size=(n_boot, b.size))
    ci_ = rng.integers(0, c.size, size=(n_boot, c.size))
    b_stat = np.median(b[bi], axis=1) if statistic == "median" else np.min(b[bi], axis=1)
    c_stat = np.median(c[ci_], axis=1) if statistic == "median" else np.min(c[ci_], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = b_stat / c_stat
    ratios = ratios[np.isfinite(ratios)]
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(ratios, alpha)) if ratios.size else float("nan")
    hi = float(np.quantile(ratios, 1.0 - alpha)) if ratios.size else float("nan")
    return {
        "ratio": point_ratio,
        "lo": lo,
        "hi": hi,
        "significant": bool(lo > 1.0 or hi < 1.0),
    }


def speedup_table(
    run: Run,
    execution: str,
    *,
    baseline_step: str = "oracle_bench",
    candidate_step: str = "jax_bench",
    n_boot: int = 10000,
    ci: float = 0.95,
    rng_seed: int = 12345,
) -> list[dict[str, Any]]:
    """Per-point Fortran->JAX speedup with a bootstrap CI.

    Pairs the two arms' timing records by parameter point and returns one row
    per point: the point, both medians, the ratio and its CI, and whether the
    interval excludes 1.0 (memo 01 §3). Points where only one arm ran (e.g. the
    oracle failed to build) are skipped.
    """
    base = {_point_key(p): t for p, t in load_timings(run, execution, baseline_step)}
    cand = {_point_key(p): t for p, t in load_timings(run, execution, candidate_step)}
    rows: list[dict[str, Any]] = []
    for key in sorted(base.keys() & cand.keys()):
        bt, ct = base[key], cand[key]
        cijson = bootstrap_ratio_ci(
            bt.get("samples_s", []), ct.get("samples_s", []),
            n_boot=n_boot, ci=ci, rng_seed=rng_seed, statistic="median",
        )
        rows.append({
            "point": json.loads(key),
            "npts": ct.get("npts"),
            "seed": ct.get("seed"),
            "treat_expansion": ct.get("treat_expansion"),
            "baseline_median_s": bt.get("median_s"),
            "candidate_median_s": ct.get("median_s"),
            "candidate_compile_s_est": ct.get("compile_s_est"),
            "speedup": cijson["ratio"],
            "speedup_ci_lo": cijson["lo"],
            "speedup_ci_hi": cijson["hi"],
            "significant": cijson.get("significant"),
        })
    return rows


def geomean_speedup(rows: list[dict[str, Any]]) -> float:
    """Geometric mean of the per-point ``speedup`` values (memo 01 §4).

    Reference-invariant suite summary. Skips non-finite/non-positive ratios.
    """
    logs = [
        math.log(r["speedup"])
        for r in rows
        if isinstance(r.get("speedup"), (int, float))
        and math.isfinite(r["speedup"])
        and r["speedup"] > 0
    ]
    if not logs:
        return float("nan")
    return float(math.exp(sum(logs) / len(logs)))


# --------------------------------------------------------------------------
# Scaling / throughput (scaling regime)
# --------------------------------------------------------------------------


def scaling_table(
    run: Run,
    execution: str,
    *,
    step: str = "jax_bench",
) -> list[dict[str, Any]]:
    """Per-``npts`` latency + throughput curve, sorted by npts (memo 02 §6)."""
    rows: list[dict[str, Any]] = []
    for point, t in load_timings(run, execution, step):
        rows.append({
            "npts": t.get("npts", point.get("npts")),
            "seed": t.get("seed", point.get("seed")),
            "treat_expansion": t.get("treat_expansion"),
            "run_min_s": t.get("min_s"),
            "run_median_s": t.get("median_s"),
            "run_std_s": t.get("std_s"),
            "compile_s_est": t.get("compile_s_est"),
            "throughput_cells_per_s_median": t.get("throughput_cells_per_s_median"),
            "throughput_cells_per_s_min": t.get("throughput_cells_per_s_min"),
            "backend": t.get("backend"),
            "device_kind": t.get("device_kind"),
            "n_reps": t.get("n_reps"),
        })
    rows.sort(key=lambda r: (r["npts"] if r["npts"] is not None else 0))
    return rows


# --------------------------------------------------------------------------
# Correctness gate (separate verdict; memo 04 §5)
# --------------------------------------------------------------------------


def equivalence_gate(
    equivalence_run: Run,
    *,
    execution: str = "orchidee-dgvm-stomate-chain-equivalence",
    jax_step: str = "jax",
    oracle_step: str = "oracle",
    atol: float = _ATOL_F64,
    rtol: float = _RTOL_F64,
) -> dict[str, Any]:
    """Re-read the equivalence Run and report whether JAX matches the oracle.

    For every parameter point where both steps succeeded, compares each shared
    stage's per-field diff against ``(atol, rtol)`` via ``framework.analysis``
    (oracle is the trusted ``desired`` per memo 04 §2). Returns a verdict dict:
    overall pass/fail, the worst max-abs/max-rel seen, and per-point/per-stage
    detail. This is the PRECONDITION a speedup claim is reported alongside, never
    folded into the speed number.
    """
    triples = fa.pair_artifacts(equivalence_run, execution, jax_step, oracle_step)
    per_point: list[dict[str, Any]] = []
    overall_pass = bool(triples)  # no comparable points => not a pass
    worst_abs = 0.0
    worst_rel = 0.0

    for point, paths_jax, paths_oracle in triples:
        stage_results: dict[str, Any] = {}
        point_pass = True
        for stage in _STAGE_KEYS:
            if stage not in paths_jax or stage not in paths_oracle:
                continue
            jax_arr = load_artifact(equivalence_run.run_dir, paths_jax[stage], "npz")
            ora_arr = load_artifact(equivalence_run.run_dir, paths_oracle[stage], "npz")
            # oracle is the trusted reference -> `desired` (memo 04 §2).
            diffs = fa.per_field_diff(jax_arr, ora_arr)
            passed = fa.apply_tolerance(diffs, atol=atol, rtol=rtol, aggregation="all_pass")
            if diffs:
                worst_abs = max(worst_abs, max(d["max_abs"] for d in diffs.values()))
                worst_rel = max(worst_rel, max(d["max_rel"] for d in diffs.values()))
            stage_results[stage] = {"pass": bool(passed), "n_fields": len(diffs)}
            point_pass = point_pass and bool(passed)
        per_point.append({"point": point, "pass": point_pass, "stages": stage_results})
        overall_pass = overall_pass and point_pass

    return {
        "execution": execution,
        "atol": atol,
        "rtol": rtol,
        "n_points": len(triples),
        "pass": bool(overall_pass),
        "worst_max_abs": float(worst_abs),
        "worst_max_rel": float(worst_rel),
        "per_point": per_point,
    }


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------


def report(
    *,
    ratio_run: Run | None = None,
    scaling_run: Run | None = None,
    equivalence_run: Run | None = None,
    ratio_execution: str = "orchidee-dgvm-stomate-chain-accel-ratio",
    scaling_execution: str = "orchidee-dgvm-stomate-chain-accel-scaling",
    atol: float = _ATOL_F64,
    rtol: float = _RTOL_F64,
    n_boot: int = 10000,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble the full acceleration verdict and (optionally) write it as JSON.

    Composes the three pieces into ONE record carrying the two verdicts memo 04
    §5 demands kept separate: a correctness gate and a speed result. The headline
    speedup is only meaningful when ``gate.pass`` is true. Returns the dict; if
    ``out_path`` is given, also writes it (the sole side effect).
    """
    out: dict[str, Any] = {
        "experiment": "orchidee-dgvm-stomate-chain-acceleration",
        "correctness_gate": None,
        "ratio": None,
        "scaling": None,
        "headline": None,
    }

    if equivalence_run is not None:
        out["correctness_gate"] = equivalence_gate(
            equivalence_run, atol=atol, rtol=rtol,
        )

    if ratio_run is not None:
        rows = speedup_table(ratio_run, ratio_execution, n_boot=n_boot)
        out["ratio"] = {
            "per_point": rows,
            "geomean_speedup": geomean_speedup(rows),
            "n_points": len(rows),
        }

    if scaling_run is not None:
        out["scaling"] = {
            "per_npts": scaling_table(scaling_run, scaling_execution),
        }

    gate = out["correctness_gate"]
    gate_pass = bool(gate["pass"]) if isinstance(gate, dict) else None
    geo = out["ratio"]["geomean_speedup"] if isinstance(out["ratio"], dict) else None
    out["headline"] = {
        "correctness_gate_pass": gate_pass,
        "geomean_fortran_to_jax_speedup": geo,
        "admissible": bool(gate_pass) if gate_pass is not None else None,
        "note": (
            "Speedup is admissible only when correctness_gate_pass is true "
            "(research memo 04 §5). Ratio is end-to-end-to-host-dict at small "
            "npts; see scaling for the JAX throughput curve at scale."
        ),
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, default=str))
    return out
