"""Stateless analysis helpers over landed Run artifacts.

These functions are pure: they take a Run (or run_dir) and read artifacts
from disk, returning Python data structures. They never mutate the Run,
never write status fields back into it, never decide pass/fail on behalf
of the caller.

Tolerance, aggregation policy, and pass/fail interpretation are arguments
to these helpers (or to caller-supplied code composed downstream of them).
They are not schema fields, not flags on StepRecord, not concerns of the
runner.

Provided helpers:

    pair_artifacts(run, execution, step_a, step_b)
    load_artifact(run_dir, rel_path, fmt)
    per_field_diff(a, b)
    apply_tolerance(diffs, atol, rtol, aggregation)
    group_by_axis(run, execution, step, axis)
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from orchidee_dgvm.framework import serializer
from orchidee_dgvm.framework.schemas import Run, StepRecord


def pair_artifacts(
    run: Run,
    execution: str,
    step_a: str,
    step_b: str,
) -> list[tuple[dict[str, Any], dict[str, str], dict[str, str]]]:
    """Return triples for points where both steps executed successfully.

    Each triple is (param_point, paths_a, paths_b), where the two paths
    dicts map output_name -> relative path within Run.run_dir.
    """
    by_point: dict[str, dict[str, StepRecord]] = {}
    for rec in run.step_records:
        if rec.execution != execution or rec.error is not None:
            continue
        if rec.step not in (step_a, step_b):
            continue
        key = _canon(rec.param_point)
        by_point.setdefault(key, {})[rec.step] = rec

    out: list[tuple[dict[str, Any], dict[str, str], dict[str, str]]] = []
    for key, steps in by_point.items():
        if step_a in steps and step_b in steps:
            out.append(
                (
                    json.loads(key),
                    steps[step_a].artifact_paths,
                    steps[step_b].artifact_paths,
                )
            )
    return out


def load_artifact(run_dir: Path, rel_path: str, fmt: str) -> Any:
    """Read one landed artifact by relative path + format."""
    return serializer.read(run_dir / rel_path, fmt)


def per_field_diff(
    a: dict[str, Any],
    b: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """For each shared key, compute {max_abs, max_rel} over the per-element
    difference. Non-numeric or shape-mismatched fields are skipped silently;
    the caller decides what counts as a missing comparison."""
    out: dict[str, dict[str, float]] = {}
    for key in a.keys() & b.keys():
        try:
            av = np.asarray(a[key], dtype=float)
            bv = np.asarray(b[key], dtype=float)
        except (TypeError, ValueError):
            continue
        if av.shape != bv.shape:
            continue
        diff = np.abs(av - bv)
        denom = np.abs(bv) + 1e-30
        out[key] = {
            "max_abs": float(np.max(diff)),
            "max_rel": float(np.max(diff / denom)),
        }
    return out


def apply_tolerance(
    diffs: dict[str, dict[str, float]],
    atol: float,
    rtol: float,
    aggregation: Literal["all_pass", "any_pass"] = "all_pass",
) -> bool:
    """Reduce per-field diffs to a single bool under (atol, rtol).

    A field passes if max_abs <= atol OR max_rel <= rtol. Aggregation
    over fields is "all_pass" (default) or "any_pass". Empty diffs return
    False so the absence of comparable fields is never silently a pass.
    """
    if not diffs:
        return False
    per_field = [
        (d["max_abs"] <= atol) or (d["max_rel"] <= rtol)
        for d in diffs.values()
    ]
    if aggregation == "all_pass":
        return all(per_field)
    if aggregation == "any_pass":
        return any(per_field)
    raise ValueError(f"unknown aggregation: {aggregation!r}")


def group_by_axis(
    run: Run,
    execution: str,
    step: str,
    axis: str,
) -> Iterable[tuple[Any, list[StepRecord]]]:
    """Yield (axis_value, records) groups along one named parameter axis.

    Records preserve insertion order within each group; groups appear in
    first-seen order.
    """
    groups: dict[str, list[StepRecord]] = {}
    order: list[Any] = []
    for rec in run.step_records:
        if rec.execution != execution or rec.step != step or rec.error is not None:
            continue
        if axis not in rec.param_point:
            continue
        val = rec.param_point[axis]
        key = _canon_scalar(val)
        if key not in groups:
            groups[key] = []
            order.append(val)
        groups[key].append(rec)
    for val in order:
        yield val, groups[_canon_scalar(val)]


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _canon(point: dict[str, Any]) -> str:
    return json.dumps(point, sort_keys=True, default=str)


def _canon_scalar(val: Any) -> str:
    if isinstance(val, (int, float, str, bool)):
        return f"{type(val).__name__}:{val}"
    return json.dumps(val, sort_keys=True, default=str)
