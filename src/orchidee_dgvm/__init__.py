"""ORCHIDEE DGVM — JAX reimplementation of the STOMATE vegetation-dynamics operators.

Sub-packages
------------
pft        : ORCHIDEE per-PFT tables and shared closures.
operators  : the leaf vegetation-dynamics operator kernels (orchidee_fire, orchidee_kill, ...).
chain      : the DGVM-STOMATE chain composition plus the forward / spin-up drivers.

Importing this top-level package is side-effect free; it does not pull in JAX.
Import the sub-modules you need (e.g. ``orchidee_dgvm.chain.jax_route``).
"""

__version__ = "0.1.0"
