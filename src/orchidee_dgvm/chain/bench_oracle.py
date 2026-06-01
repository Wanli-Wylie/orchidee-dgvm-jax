"""Atom: wall-clock benchmark of the ORCHIDEE DGVM-STOMATE chain Fortran oracle.

The "before" arm of the chain's acceleration experiment — the baseline a
Fortran->JAX speedup ratio is measured against. Times ``oracle.run`` end-to-end
at one ``(seed, npts, treat_expansion)`` point and lands the full per-rep sample
vector, so the analysis layer can form a ratio-with-CI against the JAX arm
(``bench_jax``).

What "end-to-end" means here, stated honestly (memo 01 §6, "measuring the wrong
thing"; memo 05, "state the denominator"): ``oracle.run`` does
**stdin-encode -> subprocess the Fortran ``oracle_chain`` binary -> parse
stdout** into the same dict-of-stage-dicts that ``route_chain`` returns. We time
that whole path because it is the fair comparison object: both arms are measured
as "wall-clock to obtain the per-stage ChainState dict on the host." At the tiny
``npts`` the oracle is built for, the Python encode/parse and process-spawn cost
is a real and possibly dominant share of this number — so the resulting speedup
ratio is reported as an *end-to-end-to-host-dict* figure, not a claim about the
Fortran numerical kernel in isolation. The breakdown (subprocess-only vs total)
is a documented future refinement; see the log runbook and analysis/perf.py.

There is no compile phase to separate (the binary is prebuilt by the workbench);
the first call is included in ``warmup`` only to warm OS/file caches.

Prerequisite: the workbench-built ``build/oracle_chain`` binary. ``oracle.run``
raises with the build recipe if absent. Returns ``{"timing": json}`` with only
plain-Python values.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from orchidee_dgvm.chain import oracle


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _stats(samples: list[float]) -> dict[str, float]:
    n = len(samples)
    s = sorted(samples)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n if n > 1 else 0.0
    return {
        "min_s": float(s[0]),
        "median_s": _percentile(s, 0.5),
        "mean_s": float(mean),
        "std_s": float(var**0.5),
        "p05_s": _percentile(s, 0.05),
        "p95_s": _percentile(s, 0.95),
    }


def run(
    seed: int = 0,
    npts: int = 4,
    treat_expansion: bool = True,
    n_warmup: int = 1,
    n_reps: int = 10,
) -> dict[str, Any]:
    """Benchmark ``oracle.run`` at one ``(seed, npts, treat_expansion)`` point.

    ``n_warmup`` discarded calls (cache-warming), then ``n_reps`` timed calls.
    Defaults mirror the equivalence grid (``treat_expansion=True``, small
    ``npts``) so the ratio regime measures exactly the proven-equivalent
    workload. Returns one ``timing`` dict — the same schema as ``bench_jax`` so
    the analysis layer can pair them by ``(seed, npts, treat_expansion)``.
    """
    seed = int(seed)
    npts = int(npts)
    treat_expansion = bool(treat_expansion)
    n_reps = max(1, int(n_reps))
    n_warmup = max(1, int(n_warmup))

    # Warmup (warm OS/file caches; first subprocess spawn). Also fails fast and
    # loudly here if the binary is missing (oracle.run raises with the recipe).
    warmup_samples: list[float] = []
    for _ in range(n_warmup):
        t0 = perf_counter()
        oracle.run(seed=seed, npts=npts, treat_expansion=treat_expansion)
        warmup_samples.append(perf_counter() - t0)
    warmup_s = float(min(warmup_samples))

    samples: list[float] = []
    for _ in range(n_reps):
        t0 = perf_counter()
        oracle.run(seed=seed, npts=npts, treat_expansion=treat_expansion)
        samples.append(perf_counter() - t0)

    st = _stats(samples)
    run_median = st["median_s"]
    run_min = st["min_s"]

    timing: dict[str, Any] = {
        "operator": "orchidee.dgvm_stomate.oracle.run",
        "arm": "fortran",
        "regime": "end_to_end_to_host_dict",
        "seed": seed,
        "npts": npts,
        "cells": npts,
        "treat_expansion": treat_expansion,
        "n_warmup": n_warmup,
        "n_reps": n_reps,
        "samples_s": [float(x) for x in samples],
        "warmup_s": warmup_s,
        **st,
        "throughput_cells_per_s_median": float(npts / run_median) if run_median > 0 else None,
        "throughput_cells_per_s_min": float(npts / run_min) if run_min > 0 else None,
        "includes_host_encode_parse": True,
        "binary": str(oracle.BINARY),
    }
    return {"timing": timing}
