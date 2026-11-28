"""The sources as a DISCO-EB component, and the error weights that resolve them at low ``k``."""

from __future__ import annotations

import discoeb as eb
import numpy as np
from discoeb import Component


class LineOfSightSources(Component):
    """CAMB-form temperature and polarization sources as a model component.

    It provides the Weyl potential ``k^2 phi = -4 pi G a^2 (delta_rho + 3 aH
    (rho + p) theta / k^2 + 3/2 (rho + p) sigma)`` and the unweighted parts
    of the three sources, without the ISW term: ``monopole + 5/8 Pi``, ``k
    alpha + theta_b / k`` and ``15/8 Pi``, with ``Pi`` the scattering
    source. Every species the model includes contributes through the sums
    ``delta_rho``, ``momentum`` and ``stress``. The batch
    solve and its derivatives (:func:`~discocmb.cmb_power_spectra`) share these
    equations.
    """

    def phi(
        self, delta_rho, delta_rho_streaming, momentum, stress, four_pi_G_a2, aH, k
    ):
        """Return the Weyl potential, including radiation under the streaming approximation."""
        inv_k2 = 1.0 / (k * k)
        return (
            -four_pi_G_a2
            * (
                delta_rho
                + delta_rho_streaming
                + 3.0 * aH * momentum * inv_k2
                + 1.5 * stress
            )
            * inv_k2
        )

    def monopole(self, eta, phi, delta_g):
        return -eta + 2.0 * phi + 0.25 * delta_g

    def m0(self, monopole, Pi):
        return monopole + 0.625 * Pi

    def m1(self, alpha, theta_b, k):
        inv_k2 = 1.0 / (k * k)
        return k * (alpha + theta_b * inv_k2)

    def m2(self, Pi):
        return 1.875 * Pi


def cmb_model(model):
    """Return the joint model of the DISCO-EB ``model`` with :class:`LineOfSightSources` added."""

    return eb.joint_model(model, extra=(LineOfSightSources,))


POLARIZATION_WEIGHT_K = 1.0
"""Wave number (Mpc^-1) below which the error norm scales up the photon
quadrupole and ``E_2`` by ``POLARIZATION_WEIGHT_K / k``."""

POLARIZATION_WEIGHT_MAX = 1.0e4
"""Upper limit of that weight."""


def polarization_weights(model) -> dict:
    """Return ``{state name: weight of k}``, error weights that resolve the small low-``k`` sources.

    The E-mode source is ``g Pi`` with ``Pi = sigma_g / 5 + 3/5 E_2``. Well
    below the acoustic scale both moments stay near the solve's ``atol =
    1e-4`` through recombination, so step-size control ignores them and the
    low multipoles of EE and TE come out 10 to 40 percent low. TT does not
    suffer because its sources are of order one.

    The weight ``clip(POLARIZATION_WEIGHT_K / k, 1, POLARIZATION_WEIGHT_MAX)``
    divides the tolerance of the photon quadrupole ``F_2`` and ``E_2``
    (``E_0``). It slows only the low-``k`` trajectories, which take the fewest
    steps. A batch of 128 costs 10 percent more (0.64 s against 0.58 s on an
    RTX 4070 SUPER), and EE matches CLASS to 0.35 percent from ``l = 2``. A
    scalar tolerance of 1e-5 reaches the same accuracy at 1.8 times the cost.

    The massive-neutrino bins ``psi`` get weight zero, which takes them out
    of step-size control. They stream freely to today, and resolving them
    cost a massive-neutrino batch most of its steps. With the photon
    quadrupole and ``E_2`` weighted, the spectra and the low-``l`` EE with
    reionization stay as close to CLASS without them. DISCO-EB declares
    the same zero, and naming it here keeps it under :class:`~discocmb.Pipeline`'s
    radiation weights and with a DISCO-EB that does not.

    The keys are the model's state names (:func:`discoeb.state_names`),
    the form :func:`discoeb.solve_eb` takes as ``error_weights``.
    """

    def weight(k):
        return np.clip(
            POLARIZATION_WEIGHT_K / np.asarray(k), 1.0, POLARIZATION_WEIGHT_MAX
        )

    weights: dict = {"F_2": weight, "E_0": weight}
    weights.update((n, 0.0) for n in eb.state_names(model) if n.startswith("psi_"))
    return weights
