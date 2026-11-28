"""CMB temperature and polarization source functions.

Line-of-sight integration (Seljak & Zaldarriaga 1996, :mod:`discocmb.transfer`)
builds today's anisotropy from a few local sources. They combine the
perturbation state with the visibility ``g = kappa' exp(-kappa)``:

    * ``S``: the monopole (Sachs-Wolfe) and polarization correction times
      ``g``, plus the integrated Sachs-Wolfe term ``2 Phi' exp(-kappa)``.
    * ``S_j1``: the Doppler term ``g (k alpha + theta_b / k)``.
    * ``S_j2``: the quadrupole and polarization term.

They multiply ``j_l(x)``, ``j_l'(x)`` and ``j_l''(x)`` with ``x = k (tau_0 -
tau)``. The E-mode transfer function reuses ``S_j2`` against ``j_l(x) / x^2``
(CAMB's ``sources(2)``).

**Where the sources live.** :class:`LineOfSightSources` adds them to the
DISCO-EB model, and :func:`solve_sources` asks :func:`~discoeb.solve_eb` to
keep them, plus the opacity and optical depth, at every save time
(:data:`SOURCE_KEEP`). The kernel returns six numbers per save and trajectory
instead of the full state, so a batch fits in one launch.
:func:`cmb_sources` takes the ISW term's ``phi'`` as a centered
difference of the saved potential. The analytic derivative amplifies the
solver's state error tenfold at ``l = 2``. :func:`visibility` splines
the opacity and integrates the spline for ``kappa``. A trapezoid on the save
grid overshot ``kappa'`` by 0.2 percent through recombination and lowered
``C_l`` by 0.5 percent.

**Polarization.** At low ``k`` the polarization source sits below the solve's
absolute tolerance. :func:`polarization_weights` scales up the photon
quadrupole and ``E_2`` in the error norm by ``1/k``. Without it the low
multipoles of EE and TE come out 10 to 40 percent low.
"""

from ._component import (
    POLARIZATION_WEIGHT_K,
    POLARIZATION_WEIGHT_MAX,
    LineOfSightSources,
    cmb_model,
    polarization_weights,
)
from ._solve import (
    SOURCE_CHANNELS,
    SOURCE_KEEP,
    WEIGHTED_CHANNELS,
    cmb_sources,
    solve_sources,
    source_channels,
    visibility,
    weighted_channels,
)

__all__ = [
    "POLARIZATION_WEIGHT_K",
    "POLARIZATION_WEIGHT_MAX",
    "SOURCE_CHANNELS",
    "SOURCE_KEEP",
    "WEIGHTED_CHANNELS",
    "LineOfSightSources",
    "cmb_model",
    "cmb_sources",
    "polarization_weights",
    "solve_sources",
    "source_channels",
    "visibility",
    "weighted_channels",
]
