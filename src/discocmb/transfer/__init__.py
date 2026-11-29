"""Line-of-sight integration into the temperature, E-mode and lensing potential transfer functions.

Instead of following the photon hierarchy to ``l ~ 2500``, one integral of the
sources (:mod:`discocmb.sources`) against spherical Bessel functions gives the
temperature transfer function,

    ``Theta_l(k) = int_0^{tau_0} dtau [S j_l(x) + S_j1 j_l'(x) + S_j2 j_l''(x)]``

with ``x = k (tau_0 - tau)``. The E-mode transfer function integrates the
quadrupole term against ``j_l(x) / x^2``,

    ``E_l(k) = sqrt((l+2)!/(l-2)!) int_0^{tau_0} dtau S_j2 j_l(x) / x^2``

(Zaldarriaga & Seljak 1997, CAMB's ``sources(2)``). The tables hold
``j_l(x) / x^2`` directly as a fourth Bessel row. Dividing after linear
interpolation would fail near ``x = 0``, where ``j_2(x) / x^2 -> 1/15`` and a
reionized universe still has visibility.

:func:`transfer_functions` takes what :func:`discoeb.solve_eb` kept and the
:class:`~discocmb.Grid` it solved on. A 5-point Lagrange stencil
(:func:`resample_stencil`, :func:`resample`) puts each cosmology's sources,
saved at shared scale factors and so at conformal times of its own, on the
fiducial's distances, stretched so that recombination sits on the
fiducial's dense points. :func:`project` refines them in ``ln k`` with the
band of a spline operator and contracts them against the grid's Bessel
tables in chunks of modes. :func:`lensing_transfer` projects the saved Weyl
potential against the lensing kernel, exactly at low ``l`` and by the
Limber approximation above.

FFTLog lost against the table contraction: it needs 32768 log-spaced points
to resolve recombination and costs ten times more.
"""

from ._lensing_potential import lensing_transfer
from ._projection import project
from ._resample import RESAMPLE_STENCIL, resample, resample_stencil
from ._transfer_functions import Transfers, transfer_functions

__all__ = [
    "RESAMPLE_STENCIL",
    "Transfers",
    "lensing_transfer",
    "project",
    "resample",
    "resample_stencil",
    "transfer_functions",
]
