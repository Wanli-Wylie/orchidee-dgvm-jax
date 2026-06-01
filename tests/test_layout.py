"""JAX-free smoke tests for the orchidee_dgvm package layout.

These confirm the src-layout package imports, the runtime schemas validate the
on-disk recipes and atom declarations, and the chain sampler draws a correctly
shaped entry state — without requiring JAX, a GPU, or external data. The operator
and chain kernels are exercised by the equivalence executions (which need JAX);
that is out of scope here.
"""

from __future__ import annotations

from pathlib import Path

import orchidee_dgvm
from orchidee_dgvm.framework.schemas import Atom, Execution

_ROOT = Path(__file__).resolve().parents[1]


def test_package_imports_without_jax():
    assert orchidee_dgvm.__version__


def test_executions_validate():
    files = sorted((_ROOT / "executions").glob("*.json"))
    assert files, "no execution recipes found"
    for p in files:
        Execution.model_validate_json(p.read_text())


def test_atom_declarations_validate():
    files = sorted((_ROOT / "src" / "orchidee_dgvm").rglob("*.json"))
    assert files, "no atom declarations found"
    for p in files:
        Atom.model_validate_json(p.read_text())


def test_chain_sampler_draws_entry_state():
    from orchidee_dgvm.chain.sampler import draw_entry_state

    entry = draw_entry_state(seed=0, npts=2, treat_expansion=True)
    assert entry.npts == 2
    assert entry.PFTpresent.shape == (2, 13)
