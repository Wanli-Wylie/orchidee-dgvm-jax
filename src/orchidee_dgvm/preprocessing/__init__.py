"""Real-data input pipeline — regrid observational rasters onto the model land vector.

Builds the boundary forcings (WorldClim climate) and carbon pools (Spawn & Gibbs
biomass, SoilGrids soil carbon, MOD17 NPP, ESA-CCI PFT cover) that the ``dynamics``
drivers overlay on the synthetic defaults. Needs the ``realdata`` extra
(``rasterio``, ``global-land-mask``); reads raw rasters and caches the regridded
result as npz (the cached example caches live under ``inputs/``).

Dependency direction is one way: ``dynamics`` depends on ``preprocessing``, never
the reverse.
"""
