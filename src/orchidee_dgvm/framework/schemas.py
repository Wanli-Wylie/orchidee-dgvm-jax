"""Pydantic schemas for the three runtime layers.

Atom (callable identity) -> Execution (recipe of steps over a parameter grid)
-> Run (intent + record of one execution invocation).

The schemas carry only what the runner must validate or execute. Comparison,
tolerance, pass/fail, and summary statistics are deliberately absent; see
framework/analysis.py for stateless helpers that interpret landed artifacts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


# --------------------------------------------------------------------------
# Layer 1: Atom
# --------------------------------------------------------------------------


class Atom(BaseModel):
    """A named, importable callable.

    Convention: the callable accepts keyword arguments and returns
    dict[str, Any]. The keys of the returned dict are matched against the
    OutputSpecs declared on the Step that scheduled the call.

    Subprocess binaries, external scripts, and benchmark loops are all
    wrapped at this layer as ordinary Python callables. The framework
    treats every kind of computation uniformly.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    callable: str
    description: str | None = None


# --------------------------------------------------------------------------
# Layer 2: Execution
# --------------------------------------------------------------------------


class OutputSpec(BaseModel):
    """Declares one expected output of a Step's atom call.

    The atom's return dict must contain a value at the corresponding key.
    The runner serializes that value in the declared format and lands it
    at the declared (or default) path relative to Run.run_dir.

    The landing contract is here, not in a hidden serializer convention.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal["json", "npz", "text", "bytes"]
    path: str | None = None


class Step(BaseModel):
    """One scheduled invocation of an Atom inside an Execution.

    `bind` maps the atom callable's kwargs to either:
      * a literal value (int, float, str, bool, list, dict), or
      * a parameter reference of the form "$param.{name}" where {name}
        is a key in the surrounding Execution's `parameters`.

    `outputs` declares which keys from the atom's return dict the runner
    lands and how. No step-to-step references are supported; if two
    steps need to share intermediate state, fold them into one atom.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    atom: str
    bind: dict[str, Any] = {}
    outputs: dict[str, OutputSpec] = {}


class Execution(BaseModel):
    """A runtime recipe: schedule Steps over a Cartesian product of parameters.

    Execution is a runtime concept only. It does not stand for a scientific
    question, hypothesis, or "case" in any ontology sense. Conflating
    "what we want to know" with "how we schedule the calls that produce
    evidence for it" was the specific mistake that motivated naming this
    layer Execution rather than Case.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    parameters: dict[str, list[Any]] = {}
    steps: list[Step]


# --------------------------------------------------------------------------
# Layer 3: Run
# --------------------------------------------------------------------------


class StepRecord(BaseModel):
    """Record of one (Execution x parameter point x Step) invocation.

    `artifact_paths` maps each declared output name to its path relative
    to the Run's run_dir. An errored step has empty artifact_paths and a
    non-None `error` traceback string.
    """

    model_config = ConfigDict(extra="forbid")

    execution: str
    param_point: dict[str, Any]
    step: str
    artifact_paths: dict[str, str] = {}
    started_at: datetime
    finished_at: datetime
    error: str | None = None


class Run(BaseModel):
    """One invocation of the runner over a list of Executions.

    Carries both intent (which Executions, what parameter overrides) and
    record (StepRecords, timestamps). Persisted as {run_dir}/run.json
    alongside the artifacts produced by its Steps.

    There is no run id hash, no host fingerprint, and no embedded copy of
    the Atom or Execution definitions. The Run is a working document, not
    an audit record.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    run_dir: Path
    executions: list[str]
    parameter_overrides: dict[str, dict[str, list[Any]]] = {}

    started_at: datetime | None = None
    finished_at: datetime | None = None
    step_records: list[StepRecord] = []
