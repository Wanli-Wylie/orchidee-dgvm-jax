"""ORCHIDEE DGVM — JAX reimplementation of the STOMATE vegetation-dynamics operators.

Sub-packages
------------
framework  : the Atom / Execution / Run scheduling engine (codebase-agnostic).
pft        : ORCHIDEE per-PFT tables and shared closures.
operators  : the leaf vegetation-dynamics operators (fire, kill, gap, light,
             establish, crown, cover, ...).
chain      : the composed DGVM-STOMATE chain plus forward / spin-up drivers.
analysis   : stateless interpreters over landed artifacts (performance, geomap).

Importing this top-level package is side-effect free; it does not pull in JAX.
Import the sub-modules you need (e.g. ``orchidee_dgvm.chain.jax_route``).
"""

__version__ = "0.1.0"
