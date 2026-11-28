"""DISCO-CMB: CMB angular power spectra from DISCO-EB's Einstein-Boltzmann solve.

The computation has four stages, one subpackage each:

1. :mod:`discocmb.sources`: the line-of-sight sources, which DISCO-EB's
   kernel evaluates at every save time.
2. :mod:`discocmb.transfer`: line-of-sight integration into the
   temperature, E-mode and lensing potential transfer functions.
3. :mod:`discocmb.spectra`: the unlensed TT, TE, EE and lensing potential
   spectra, and the pipelines that run every stage.
4. :mod:`discocmb.lensing`: the lensed spectra.

:mod:`discocmb.grids` builds the grids the stages share. The package talks
to DISCO-EB only through :mod:`discoeb`.
"""

from .grids import Grids
from .lensing import lensed_spectra, lensing_tables
from .spectra import Pipeline, Spectra, cmb_power_spectra

__all__ = [
    "Grids",
    "Pipeline",
    "Spectra",
    "cmb_power_spectra",
    "lensed_spectra",
    "lensing_tables",
]
