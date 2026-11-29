"""CMB power spectra from the transfer functions, and :func:`solve_cmb`, which runs every step.

The transfer functions of :mod:`discocmb.transfer` and the primordial
curvature spectrum give

    ``C_l^{XY} = 4 pi int dln k  P_R(k) X_l(k) Y_l(k)``,   ``P_R = A_s (k/k_p)^{n_s - 1}``

where ``X`` and ``Y`` stand for the temperature ``Theta_l`` or the E-mode
``E_l``, and the lensing potential's ``C_l^{psi psi}`` by the same
integral, exact at low ``l`` and Limber above
(:func:`lensing_potential_spectrum`). :func:`cmb_power_spectrum` takes any
primordial spectrum (:func:`power_law` by default) and returns
:class:`Spectra` at every multipole.

:func:`solve_cmb` runs the steps for a batch in one call: the solve, the
transfer functions and :func:`cmb_power_spectrum`. It is differentiable in
the cosmologies' parameters.
"""

from ._solve import solve_cmb
from ._spectrum import (
    Spectra,
    cmb_power_spectrum,
    lensing_potential_spectrum,
    power_law,
    weighted_spectra,
)

__all__ = [
    "Spectra",
    "cmb_power_spectrum",
    "lensing_potential_spectrum",
    "power_law",
    "solve_cmb",
    "weighted_spectra",
]
