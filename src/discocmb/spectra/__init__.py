"""CMB power spectra from the transfer functions, and the two pipelines that end here.

The transfer functions of :mod:`discocmb.transfer` and the primordial
curvature spectrum give

    ``C_l^{XY} = 4 pi int dln k  P_R(k) X_l(k) Y_l(k)``,   ``P_R = A_s (k/k_p)^{n_s - 1}``

where ``X`` and ``Y`` stand for the temperature ``Theta_l`` or the E-mode
``E_l``, and the lensing potential's ``C_l^{psi psi}`` by the same
integral, exact at low ``l`` and Limber above
(:func:`lensing_potential_spectrum`). :func:`to_dl` converts to ``D_l =
l(l+1) C_l / 2pi`` in ``muK^2``. A :class:`Spectra` holds the three spectra
(``tt, te, ee``).

Two pipelines run every stage from the solve to here:

* :func:`cmb_power_spectra` returns the unlensed spectra of a batch at
  chosen multipoles in one call, and the lensing potential's on request.
  Passed ``inputs``, it is differentiable in them.
* :class:`Pipeline` returns the unlensed, lensed and lensing potential
  spectra at every multipole to ``L_MAX`` as one traceable program, with
  the operators as arguments, for an inference loop. Its grids and
  quadrature hold the damping tail within 0.5 percent of CLASS.
"""

from ._cmb_power_spectra import DERIVATIVE_N_K_FINE, N_K_FINE, cmb_power_spectra
from ._pipeline import L_MAX, Pipeline
from ._unlensed import (
    Spectra,
    cl_integral,
    cl_triplet,
    lensing_potential_spectrum,
    primordial_spectrum,
    to_dl,
    unlensed_spectra,
    weighted_spectra,
)

__all__ = [
    "DERIVATIVE_N_K_FINE",
    "L_MAX",
    "N_K_FINE",
    "Pipeline",
    "Spectra",
    "cl_integral",
    "cl_triplet",
    "cmb_power_spectra",
    "lensing_potential_spectrum",
    "primordial_spectrum",
    "to_dl",
    "unlensed_spectra",
    "weighted_spectra",
]
