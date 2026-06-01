"""Atom: wall-clock benchmark of the ORCHIDEE DGVM-STOMATE chain JAX route.

The "after" arm of the chain's acceleration experiment. Times
``jax_route.route_chain`` end-to-end (entry-state draw is excluded; only the
threaded leaf composition is timed) following the JAX-benchmarking discipline
synthesised in ``research/refactoring-performance-measurement/`` (memos 01/03):

  * **Separate compile from run.** The first call to ``route_chain`` JIT-compiles
    all seven leaf ``JITTED_OP``s; subsequent calls reuse the cache. One timed
    warmup call captures compile+run; the steady-state loop captures run only.
    ``compile_s`` is reported as ``warmup_s - run_median`` (a lower-bound estimate
    of pure compile cost — see memo 03 §4.1/§4.4).
  * **Force device completion.** ``route_chain`` returns host ``numpy`` arrays
    (every ``_materialize_outputs`` calls ``np.asarray`` on the device buffers),
    so each call blocks until the accelerator finishes — the ``block_until_ready``
    requirement of memo 03 §4 is satisfied structurally by that numpy round-trip,
    so no explicit ``.block_until_ready()`` is needed.
  * **Fixed shapes across the loop** (one ``npts`` per call) so no silent
    recompilation contaminates the steady-state samples (memo 03 §4.3).
  * **Land the full per-rep sample vector**, not just summary stats, so the
    analysis layer can bootstrap a ratio confidence interval (memo 01 §2/§3).

This is a FORWARD/timing run, not a differential test — correctness is the job
of ``orchidee-dgvm-stomate-chain-equivalence``. The acceleration Execution that
schedules this atom reuses that equivalence grid for the ratio regime, so the
benchmarked workload is exactly the one already proven equivalent (memo 04 §5:
speed is reported only alongside a passed correctness gate).

Returns ``{"timing": {...plain-python...}}`` (lands as one JSON). Every value is
a Python ``int``/``float``/``str``/``bool``/``list`` — never a numpy scalar —
because the framework JSON serializer's numpy fallback is lossy.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # mandatory float64 (repo convention)

from orchidee_dgvm.chain.jax_route import (  # noqa: E402
    _entry_to_routing_dict,
    route_chain,
)
from orchidee_dgvm.chain.sampler import (  # noqa: E402
    draw_chain_inputs,
    draw_entry_state,
)


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile over an already-sorted list (q in [0,1])."""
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
    """Min / median / mean / std / IQR over per-rep run times (seconds)."""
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
    npts: int = 64,
    treat_expansion: bool = False,
    n_warmup: int = 1,
    n_reps: int = 20,
    count_flops: bool = False,
    backend: str | None = None,
) -> dict[str, Any]:
    """Benchmark ``route_chain`` at one ``(seed, npts, treat_expansion)`` point.

    ``n_warmup`` calls are run-and-discarded (the first compiles); ``n_reps``
    calls are then timed with ``perf_counter`` around a host-synchronising call.
    Returns one ``timing`` dict carrying the per-rep samples, summary stats,
    derived throughput (cells/s), an estimated compile cost, and the full
    environment fingerprint (memo 03 §6: a benchmark record carries its own
    seed, versions and machine state).

    ``treat_expansion`` defaults to ``False`` — ``True`` unrolls establish's
    per-cell Python loop under ``jax.jit`` and compiles very slowly at large
    ``npts`` (channel docs 01 §5 / 05 §5). The ratio regime overrides it to
    ``True`` to match the equivalence grid; the scaling regime keeps it ``False``.
    """
    npts = int(npts)
    seed = int(seed)
    treat_expansion = bool(treat_expansion)
    n_reps = max(1, int(n_reps))
    n_warmup = max(1, int(n_warmup))

    # Backend guard+label. JAX picks its backend at process start (env
    # JAX_PLATFORMS / the installed wheel); this atom cannot switch it, only
    # verify it. When the scheduling Execution pins a `backend`, fail loudly if
    # the live backend disagrees so a mislaunched process can never record (say)
    # CPU timings under a gpu label.
    requested_backend = str(backend).lower() if backend is not None else None
    if requested_backend is not None:
        active_backend = jax.default_backend()
        if not active_backend.lower().startswith(requested_backend):
            raise RuntimeError(
                f"bench_jax: requested backend {requested_backend!r} but JAX is "
                f"running on {active_backend!r}. Launch this process with the "
                f"matching environment (e.g. JAX_PLATFORMS=cpu for cpu, the CUDA "
                f"wheel for gpu) before invoking the runner."
            )

    # Build inputs ONCE, outside the timed region (memo 01 §6: don't time setup).
    entry = draw_entry_state(seed=seed, npts=npts, treat_expansion=treat_expansion)
    state = _entry_to_routing_dict(entry)
    chain_inputs = draw_chain_inputs(seed=seed, npts=npts)

    def _one_call() -> dict[str, Any]:
        return route_chain(state, chain_inputs, treat_expansion=treat_expansion)

    # ---- warmup: compile + run (timed, but discarded from steady state) ----
    warmup_samples: list[float] = []
    for _ in range(n_warmup):
        t0 = perf_counter()
        out = _one_call()
        # `out` is a dict of dicts of numpy arrays -> device sync already forced.
        warmup_samples.append(perf_counter() - t0)
    warmup_s = float(min(warmup_samples))

    # ---- steady state: run only (compile cache warm) ----
    samples: list[float] = []
    for _ in range(n_reps):
        t0 = perf_counter()
        _one_call()
        samples.append(perf_counter() - t0)

    st = _stats(samples)
    run_median = st["median_s"]
    run_min = st["min_s"]

    # FLOP estimate is intentionally optional and best-effort: route_chain is a
    # Python composition of separately-jitted leaves, not one fused graph, so
    # there is no single `cost_analysis`. Left None unless explicitly requested
    # (and even then summing per-leaf is out of scope here) — memo 02 §1/§7
    # makes wall-clock the defensible headline; FLOP/roofline is a later pass.
    flops = None
    if count_flops:
        flops = None  # placeholder for a future per-leaf cost_analysis sum.

    backend = jax.default_backend()
    devices = jax.devices()
    x64 = str(jnp.zeros(1).dtype)

    timing: dict[str, Any] = {
        # --- what was measured ---
        "operator": "orchidee.dgvm_stomate.jax_route.route_chain",
        "arm": "jax",
        "regime": "single_call_latency",
        "seed": seed,
        "npts": npts,
        "cells": npts,  # one chain "cell" == one npts grid column
        "treat_expansion": treat_expansion,
        # --- timing (seconds) ---
        "n_warmup": n_warmup,
        "n_reps": n_reps,
        "samples_s": [float(x) for x in samples],
        "warmup_s": warmup_s,
        "compile_s_est": float(max(0.0, warmup_s - run_median)),
        **st,
        # --- derived figures of merit ---
        "throughput_cells_per_s_median": float(npts / run_median) if run_median > 0 else None,
        "throughput_cells_per_s_min": float(npts / run_min) if run_min > 0 else None,
        "flops": flops,
        # --- environment fingerprint (memo 03 §6) ---
        "jax_version": str(jax.__version__),
        "backend": str(backend),
        "requested_backend": requested_backend,
        "device_count": int(len(devices)),
        "device_kind": str(devices[0].device_kind) if devices else "unknown",
        "x64_dtype": x64,
        "dt_days": 1.0,
    }
    return {"timing": timing}
