"""Weak lensing of the CMB temperature and polarization spectra.

This stage lenses the spectra. The lensing potential spectrum it needs
comes from two earlier stages, its transfer function from
:mod:`discocmb.transfer` and its spectrum from :mod:`discocmb.spectra`.

1. **Lensing potential spectrum** ``C_l^{psi psi}``, from the Weyl potential
   the kernel saves (the fourth source channel of :mod:`discocmb.sources`).
   The lensing potential integrates the Weyl potential along the line of
   sight (Lewis & Challinor 2006, eq. 4.6, CAMB's ``sources(3)``):

   ``psi(n) = -2 int_0^{chi_*} dchi (chi_* - chi) / (chi chi_*) phi_W(chi n, tau_0 - chi)``,

   so ``Theta_l^psi(k) = -2 int dchi W(chi) phi_W(k, tau_0 - chi) j_l(k chi)``
   and ``C_l^{psi psi} = 4 pi int dln k P_R(k) |Theta_l^psi(k)|^2``, with the
   normalization of :func:`discocmb.spectra.cl_integral`. The kernel is
   broad in ``chi``, so the transfer function is smooth in ``k``. The solved
   modes suffice for the quadrature, and the projection is a small matrix
   product per cosmology (:func:`~discocmb.transfer.exact_lensing_operator`,
   :func:`~discocmb.transfer.lensing_transfer`).

2. **Lensed spectra**, by the full-sky correlation-function method of
   Challinor & Lewis (2005, Phys. Rev. D 71, 103010) in the form of CAMB's
   ``CorrFuncFullSky``. It keeps the isotropic part of the deflection to all
   orders, ``F_l = exp(-l(l+1) sigma^2/2)``, and the anisotropic part to
   second order in ``c_l = l(l+1) C_gl,2 / 2``. With ``b_l = (2l+1)/(4pi)``
   the lensed correlation functions are

   ``xi   = sum_l b_l C_l^TT F_l [d_00 + c_l d_{1-1} + c_l^2/4 (d_00 + d_{2-2})]``,
   ``xi_+ = sum_l b_l C_l^EE F_l [d_22 + c_l d_13 + c_l^2/4 (d_22 + d_04)]``,
   ``xi_- = sum_l b_l C_l^EE F_l [d_{2-2} + c_l/2 (d_{1-1} + d_{3-3}) + c_l^2/8 (2 d_{2-2} + d_00 + d_{4-4})]``,
   ``xi_X = sum_l b_l C_l^TE F_l [d_20 + c_l/2 (d_11 + d_{1-3}) + c_l^2/8 (3 d_20 + d_{2-4})]``,

   where ``d_{mm'} = d^l_{mm'}(beta)`` are Wigner d-functions,
   ``sigma^2(beta) = C_gl(0) - C_gl(beta)``, ``C_gl = sum_l b_l l(l+1) C_l^psi
   d^l_11`` and ``C_gl,2`` is the same sum with ``d^l_{1-1}``. Gauss-Legendre
   quadrature in ``cos(beta)`` transforms them back: ``C~_l^TT = 2 pi int xi
   d^l_00``, ``C~_l^TE = 2 pi int xi_X d^l_20``, ``C~_l^EE +- C~_l^BB = 2 pi
   int xi_+- d^l_{2 +-2}``. The d-functions depend only on ``l_max`` and the
   node count, so :func:`lensing_tables` builds them once.
   :func:`lensed_spectra` then needs a few dozen matrix products per
   cosmology. It sums over every multipole, and :func:`every_ell`
   splines the sampled spectra onto them.

   Only the lensing correction goes through the quadrature. The unlensed
   correlation function is each sum above with ``F_l = 1`` and no ``c_l``
   terms, and it transforms back to the unlensed spectrum, so

   ``C~_l = C_l + 2 pi int (xi_lensed - xi_unlensed) d^l``,

   with ``F_l - 1`` in the leading term of each difference. The difference
   decays with angle: :func:`lensing_tables` drops the nodes beyond
   ``beta_max`` (``pi / 8`` by default) and tapers the weights to zero
   before it, which leaves the spectra within 2e-5 of the full range for an
   eighth of the nodes. The
   large low-``l`` power also stays out of the single-precision sums, whose
   rounding it would otherwise spread over the damping tail (4e-3 of TT at
   ``l = 2500``).
"""

from ._lensed import LensedSpectra, every_ell, lensed_spectra
from ._tables import D_TABLES, LensingTables, lensing_tables

__all__ = [
    "D_TABLES",
    "LensedSpectra",
    "LensingTables",
    "every_ell",
    "lensed_spectra",
    "lensing_tables",
]
