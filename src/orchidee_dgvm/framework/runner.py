"""Runner: executes a Run by scheduling the Steps declared by its Executions.

The runner is deliberately dumb:

    1. resolve the Cartesian product of each Execution's parameters
       (merged with the Run's parameter_overrides)
    2. for each grid point, invoke each Step's atom callable with bound kwargs
    3. land each declared output via the serializer
    4. append a StepRecord per invocation

It does not interpret outputs, decide pass/fail, or compute statistics.
That is the responsibility of stateless functions in framework.analysis (or
user code) operating over the landed artifacts.
"""

from __future__ import annotations

import traceback
from datetime import datetime
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Any, Callable

from orchidee_dgvm.framework import serializer
from orchidee_dgvm.framework.schemas import (
    Atom,
    Execution,
    Run,
    Step,
    StepRecord,
)


def execute_run(
    run: Run,
    atoms: dict[str, Atom],
    executions: dict[str, Execution],
) -> Run:
    """Execute the Run end-to-end. Mutates and returns the same Run object."""
    run.started_at = datetime.now()
    run.run_dir.mkdir(parents=True, exist_ok=True)

    for execution_name in run.executions:
        execution = _require(executions, execution_name, "Execution")
        overrides = run.parameter_overrides.get(execution_name, {})
        param_grid = _resolve_parameters(execution, overrides)

        for point in param_grid:
            for step in execution.steps:
                atom = _require(atoms, step.atom, "Atom")
                record = _invoke_step(
                    run_dir=run.run_dir,
                    execution_name=execution_name,
                    point=point,
                    step=step,
                    atom=atom,
                )
                run.step_records.append(record)

    run.finished_at = datetime.now()
    _persist_run(run)
    return run


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _resolve_parameters(
    execution: Execution,
    overrides: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Cartesian product of (parameter_name -> values). Overrides win per-key."""
    combined: dict[str, list[Any]] = {**execution.parameters, **overrides}
    if not combined:
        return [{}]
    names = list(combined.keys())
    value_lists = [combined[n] for n in names]
    return [dict(zip(names, point)) for point in product(*value_lists)]


def _invoke_step(
    *,
    run_dir: Path,
    execution_name: str,
    point: dict[str, Any],
    step: Step,
    atom: Atom,
) -> StepRecord:
    started = datetime.now()
    try:
        bound = _resolve_bind(step.bind, point)
        func = _import_callable(atom.callable)
        result = func(**bound)
        if not isinstance(result, dict):
            raise TypeError(
                f"Atom {atom.name!r} must return dict[str, Any], got "
                f"{type(result).__name__}"
            )
        paths = _land_outputs(run_dir, execution_name, point, step, result)
        return StepRecord(
            execution=execution_name,
            param_point=point,
            step=step.name,
            artifact_paths=paths,
            started_at=started,
            finished_at=datetime.now(),
        )
    except Exception:
        return StepRecord(
            execution=execution_name,
            param_point=point,
            step=step.name,
            artifact_paths={},
            started_at=started,
            finished_at=datetime.now(),
            error=traceback.format_exc(),
        )


def _resolve_bind(bind: dict[str, Any], point: dict[str, Any]) -> dict[str, Any]:
    """Replace "$param.{name}" string values in bind with point[name]."""
    resolved: dict[str, Any] = {}
    for key, value in bind.items():
        if isinstance(value, str) and value.startswith("$param."):
            param_name = value[len("$param.") :]
            if param_name not in point:
                raise KeyError(
                    f"bind references missing parameter: {value!r} (point has {list(point)})"
                )
            resolved[key] = point[param_name]
        else:
            resolved[key] = value
    return resolved


def _land_outputs(
    run_dir: Path,
    execution_name: str,
    point: dict[str, Any],
    step: Step,
    result: dict[str, Any],
) -> dict[str, str]:
    """Serialize each declared output; return {output_name: relative_path}."""
    landing_dir = _default_landing_dir(run_dir, execution_name, point, step)
    paths: dict[str, str] = {}
    for out_name, spec in step.outputs.items():
        if out_name not in result:
            raise KeyError(
                f"Step {step.name!r} declared output {out_name!r}, but atom "
                f"{step.atom!r} returned only {sorted(result)}"
            )
        ext = serializer.default_extension(spec.format)
        target = (run_dir / spec.path) if spec.path is not None else landing_dir / f"{out_name}.{ext}"
        serializer.write(target, spec.format, result[out_name])
        paths[out_name] = str(target.relative_to(run_dir))
    return paths


def _default_landing_dir(
    run_dir: Path,
    execution_name: str,
    point: dict[str, Any],
    step: Step,
) -> Path:
    if point:
        point_label = "p=" + ",".join(f"{k}={point[k]}" for k in sorted(point))
    else:
        point_label = "p=()"
    return run_dir / "artifacts" / execution_name / point_label / step.name


def _import_callable(callable_str: str) -> Callable[..., Any]:
    if ":" not in callable_str:
        raise ValueError(
            f"Atom.callable must be 'module.path:attribute', got {callable_str!r}"
        )
    module_path, attr = callable_str.split(":", 1)
    module = import_module(module_path)
    return getattr(module, attr)


def _require(catalog: dict[str, Any], name: str, kind: str) -> Any:
    if name not in catalog:
        raise KeyError(f"unknown {kind}: {name!r} (catalog has {sorted(catalog)})")
    return catalog[name]


def _persist_run(run: Run) -> None:
    (run.run_dir / "run.json").write_text(run.model_dump_json(indent=2))
