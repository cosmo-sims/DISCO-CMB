"""Line-of-sight integration into the temperature, E-mode and lensing potential transfer functions.

Instead of following the photon hierarchy to ``l ~ 2500``, one integral of the
sources (:mod:`discocmb.sources`) against spherical Bessel functions gives the
temperature transfer function,

    ``Theta_l(k) = int_0^{tau_0} dtau [S j_l(x) + S_j1 j_l'(x) + S_j2 j_l''(x)]``

with ``x = k (tau_0 - tau)``. The E-mode transfer function integrates the
quadrupole term against ``j_l(x) / x^2``,

    ``E_l(k) = sqrt((l+2)!/(l-2)!) int_0^{tau_0} dtau S_j2 j_l(x) / x^2``

(Zaldarriaga & Seljak 1997, CAMB's ``sources(2)``). The projection tabulates
``j_l(x) / x^2`` directly as a fourth Bessel row. Dividing after linear
interpolation would fail near ``x = 0``, where ``j_2(x) / x^2 -> 1/15`` and a
reionized universe still has visibility.

**Projection.** :func:`projection_operator` and :func:`project` work
as matrix products on grids the batch shares. A 5-point Lagrange stencil
(:func:`resample_stencil`, :func:`resample`) resamples each cosmology's sources, saved at
shared scale factors and so at conformal times of its own, onto one grid
``chi = tau0_ref - tau``, a
precomputed spline matrix refines them in ``ln k``, and a batched GEMM
contracts them against one weighted table of ``j_l``, ``j_l'`` and ``j_l''``.
The shared ``chi`` grid costs 2e-4 in ``D_l`` and ``float32`` another 2.6e-4.
It takes 0.25 ms per cosmology (2.3 ms in ``float64``), against 13 ms for a
per-cosmology spline and Bessel evaluation. FFTLog lost: it needs 32768
log-spaced points to resolve recombination and costs ten times more.

**The lensing potential.** :func:`lensing_transfer` projects the saved Weyl
potential against the lensing kernel, exactly below :data:`LIMBER_LMIN`
(:func:`exact_lensing_operator`) and by the Limber approximation above
(:func:`limber_spline`, :func:`limber_k`).

**Stretched grid.** :func:`stretched_projection`, the projection of
:class:`~discocmb.Pipeline`, stretches the ``chi`` grid per cosmology so
that recombination sits on the fiducial's dense points.
"""

from ._lensing_potential import (
    LIMBER_LMIN,
    exact_lensing_operator,
    lensing_operators,
    lensing_transfer,
    limber_k,
    limber_spline,
)
from ._projection import (
    PROJECTION_BUDGET_BYTES,
    ProjectionOperator,
    k_band,
    project,
    projection_k_chunk,
    projection_operator,
)
from ._resample import RESAMPLE_STENCIL, resample, resample_stencil
from ._stretched import stretched_projection
from ._transfer_functions import TransferGrids, Transfers, transfer_functions

__all__ = [
    "LIMBER_LMIN",
    "PROJECTION_BUDGET_BYTES",
    "RESAMPLE_STENCIL",
    "ProjectionOperator",
    "TransferGrids",
    "Transfers",
    "exact_lensing_operator",
    "k_band",
    "lensing_operators",
    "lensing_transfer",
    "limber_k",
    "limber_spline",
    "project",
    "projection_k_chunk",
    "projection_operator",
    "resample",
    "resample_stencil",
    "stretched_projection",
    "transfer_functions",
]
