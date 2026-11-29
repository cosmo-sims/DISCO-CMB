"""DISCO-CMB: CMB angular power spectra from DISCO-EB's Einstein-Boltzmann solve.

A batch takes three steps on a grid shaped by a fiducial cosmology
(:class:`Grid`):

1. :func:`discoeb.solve_eb` keeps the line-of-sight sources, which the
   component :class:`LineOfSightSources` evaluates in its kernel
   (``keep=[LineOfSightSources.keep]``), with :func:`error_weights`.
2. :func:`transfer_functions` projects them onto the multipoles.
3. :func:`cmb_power_spectrum` integrates the transfer functions over the
   wave modes against a primordial spectrum.

:func:`solve_cmb` runs the three in one call, and :func:`lensed_spectra`
lenses the result. Each step is a subpackage of building blocks:
:mod:`discocmb.sources`, :mod:`discocmb.grids`, :mod:`discocmb.transfer`,
:mod:`discocmb.spectra` and :mod:`discocmb.lensing`. The package talks to
DISCO-EB only through :mod:`discoeb`.
"""

from .grids import Grid
from .lensing import lensed_spectra
from .sources import LineOfSightSources, error_weights
from .spectra import Spectra, cmb_power_spectrum, solve_cmb
from .transfer import transfer_functions

__all__ = [
    "Grid",
    "LineOfSightSources",
    "Spectra",
    "cmb_power_spectrum",
    "error_weights",
    "lensed_spectra",
    "solve_cmb",
    "transfer_functions",
]
