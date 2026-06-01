"""JAX-free smoke tests for the orchidee_dgvm package layout.

These confirm the package imports and the chain's state schema draws a correctly
shaped entry state, without requiring JAX, a GPU, or external data. The operator
and chain kernels themselves are exercised by running the chain (which needs
JAX); that is out of scope here.
"""

from __future__ import annotations

import orchidee_dgvm
from orchidee_dgvm.dynamics.state import default_initial_state
from orchidee_dgvm.pft import pft_tables


def test_package_imports():
    assert orchidee_dgvm.__version__


def test_pft_tables_consistent():
    # the canonical per-PFT tables the operator kernels rely on
    assert len(pft_tables.NATURAL) == len(pft_tables.IS_TREE)


def test_chain_sampler_draws_entry_state():
    entry = default_initial_state(seed=0, npts=2, treat_expansion=True)
    assert entry.npts == 2
    assert entry.PFTpresent.shape == (2, 13)
