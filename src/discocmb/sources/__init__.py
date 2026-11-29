"""CMB temperature and polarization source functions, kept by DISCO-EB's solve.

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

**The solve.** :class:`LineOfSightSources` is a DISCO-EB component, which
:func:`discoeb.solve_eb` compiles into its kernel when passed as ``extra``.
With ``keep=[LineOfSightSources.keep]`` the kernel returns seven numbers per
save and trajectory instead of the full state, so a batch fits in one
launch::

    values = discoeb.solve_eb(
        cosmologies, grid.k_values, grid.a_save,
        extra=[LineOfSightSources],
        keep=[LineOfSightSources.keep],
        error_weights=error_weights(type(cosmologies[0])),
    )

:func:`error_weights` resolves the small polarization sources at low ``k``.
Without it the low multipoles of EE and TE come out 10 to 40 percent low.

**The weighting.** :func:`weighted_channels` multiplies the kept sources by
the visibility, and :func:`cmb_sources` adds the ISW term as a centered
difference of the saved potential. :func:`visibility` splines a tabulated
opacity for the grid's summary of the fiducial. A trapezoid on the save grid
overshot ``kappa'`` by 0.2 percent through recombination and lowered
``C_l`` by 0.5 percent.
"""

from ._channels import cmb_sources, visibility, weighted_channels
from ._component import (
    K_MAX_CMB,
    LENSING_RADIATION_WEIGHT,
    POLARIZATION_WEIGHT_K,
    POLARIZATION_WEIGHT_MAX,
    LineOfSightSources,
    error_weights,
)

__all__ = [
    "K_MAX_CMB",
    "LENSING_RADIATION_WEIGHT",
    "POLARIZATION_WEIGHT_K",
    "POLARIZATION_WEIGHT_MAX",
    "LineOfSightSources",
    "cmb_sources",
    "error_weights",
    "visibility",
    "weighted_channels",
]
