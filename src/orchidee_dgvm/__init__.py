"""ORCHIDEE DGVM — JAX reimplementation of the STOMATE vegetation-dynamics operators.

Sub-packages
------------
pft        : ORCHIDEE per-PFT tables and shared closures.
operators  : the leaf vegetation-dynamics operator kernels (orchidee_fire, orchidee_kill, ...).
dynamics   : the DGVM-STOMATE composition (``step``) plus the forward / spin-up drivers.
preprocessing : real-data ingestion — regrids WorldClim climate + carbon-pool
             datasets onto the model land vector (needs the ``realdata`` extra).

Importing this top-level package is side-effect free; it does not pull in JAX.
Import the sub-modules you need (e.g. ``orchidee_dgvm.dynamics.step``).
"""

__version__ = "0.1.0"
