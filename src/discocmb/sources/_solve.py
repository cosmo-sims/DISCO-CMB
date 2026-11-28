"""The solve that keeps the sources, the visibility and the visibility weighting."""

from __future__ import annotations

import discoeb as eb
import jax
import jax.numpy as jnp
import numpy as np

from .._cosmology import as_cosmologies
from ._component import LineOfSightSources, polarization_weights

SOURCE_CHANNELS = 7
"""Numbers the solve keeps per save (:data:`SOURCE_KEEP`).

``m0, m1, m2, phi, kappa', kappa, tau``: the three unweighted sources, the
Weyl potential, the opacity, the optical depth from the start and the
conformal time. :func:`weighted_channels` turns the first six into ``S_noisw,
S_j1, S_j2, phi, exp(-kappa)``."""

WEIGHTED_CHANNELS = 5
"""Numbers per save after weighting: ``S_noisw, S_j1, S_j2, phi, exp(-kappa)``."""

# =============================================================================
# The visibility function
# =============================================================================


def _grad_last(y, x):
    """Return ``dy/dx`` along the last axis by centered differences."""

    mid = (y[..., 2:] - y[..., :-2]) / (x[..., 2:] - x[..., :-2])
    first = (y[..., 1:2] - y[..., :1]) / (x[..., 1:2] - x[..., :1])
    last = (y[..., -1:] - y[..., -2:-1]) / (x[..., -1:] - x[..., -2:-1])
    return jnp.concatenate([first, mid, last], axis=-1)


VISIBILITY_REFINEMENT = 16
"""Sub-intervals per thermodynamics-table interval in the optical-depth integral."""


def visibility(tau_grid, opacity, tau_save, tau0):
    """Return ``(kappa', g, exp(-kappa))`` on the save grid from a tabulated opacity.

    A cubic spline of ``ln kappa'`` in ``ln tau`` interpolates the opacity,
    and integrating it on a :data:`VISIBILITY_REFINEMENT`-fold finer grid
    gives ``kappa(tau) = int_tau^{tau0} kappa' dtau'``. A trapezoid on the save
    grid is not accurate enough. ``kappa'`` drops by ``e`` every ~15 Mpc
    through recombination, so on a 3 Mpc grid the trapezoid overshoots
    ``kappa`` by ~3e-3 near ``kappa ~ 1`` and lowers every ``C_l`` by 0.5
    percent. Past ``tau0`` both ``g`` and ``exp(-kappa)`` are zero, which
    zeroes the sources there.
    """

    from scipy.interpolate import CubicSpline

    tau_grid = np.asarray(tau_grid, dtype=np.float64)
    opacity = np.asarray(opacity, dtype=np.float64)
    log_spline = CubicSpline(np.log(tau_grid), np.log(opacity))

    n = len(tau_grid)
    fine = np.exp(
        np.linspace(
            np.log(tau_grid[0]), np.log(tau0), VISIBILITY_REFINEMENT * (n - 1) + 1
        )
    )
    kappa_prime_fine = np.exp(log_spline(np.log(fine)))
    kappa_fine = np.concatenate(
        [
            np.cumsum(
                (0.5 * (kappa_prime_fine[1:] + kappa_prime_fine[:-1]) * np.diff(fine))[
                    ::-1
                ]
            )[::-1],
            [0.0],
        ]
    )

    live = tau_save <= tau0
    tau_live = np.minimum(tau_save, tau0)
    kappa_prime = np.where(live, np.exp(log_spline(np.log(tau_live))), 0.0)
    kappa = np.interp(tau_live, fine, kappa_fine)
    emk = np.where(live, np.exp(-kappa), 0.0)
    return kappa_prime, kappa_prime * emk, emk


# =============================================================================
# Visibility weighting and the ISW term
# =============================================================================


def weighted_channels(channels):
    """Turn the kept channels into ``S_noisw, S_j1, S_j2, phi, exp(-kappa)``.

    ``channels`` is ``(n_cosmo, 7, n_k, n_save)``, the last save today. The
    optical depth to today is ``kappa(tau_0) - kappa(tau)``, with
    ``kappa(tau_0)`` read at the last save. The large early-time part
    cancels in the difference, so ``exp(-kappa)`` keeps the accuracy of the
    kernel's increments.
    """

    m0, m1, m2, phi, kappa_prime, kappa = (channels[:, i] for i in range(6))
    emk = jnp.exp(-(kappa[:, :, -1:] - kappa))
    g = kappa_prime * emk
    return jnp.stack([g * m0, g * m1, g * m2, phi, emk], axis=1)


@jax.jit
def source_channels(recorded):
    """Return ``(tau, chi_star, weighted channels)`` from the kept ``(n_cosmo, 7, n_k, n_save)``.

    ``tau``, ``(n_cosmo, n_save)``, holds each cosmology's conformal time at
    the saved scale factors, a state of the solve whose last value is its
    conformal age ``tau0``. Applies :func:`weighted_channels` and finds
    ``chi_star = tau0 - tau_star``, the distance to each cosmology's
    visibility peak. The first wave mode suffices for both since every mode
    shares the background. Jitting it as one program avoids a dozen eager
    passes over a gigabyte of sources.
    """

    weighted = weighted_channels(recorded)
    tau = recorded[:, 6, 0]
    g = recorded[:, 4, 0] * weighted[:, 4, 0]  # kappa' exp(-kappa)
    peak = jnp.argmax(g, axis=1)
    tau_star = jnp.take_along_axis(tau, peak[:, None], axis=1)[:, 0]
    return tau, tau[:, -1] - tau_star, weighted


def cmb_sources(channels, tau):
    """Return ``(S, S_j1, S_j2)`` as ``(..., 3, n_k, n_tau)`` from the weighted channels.

    ``channels`` is ``(..., 5, n_k, n_tau)`` and ``tau`` their conformal
    times, broadcastable against the last two axes. Centered differences of
    ``phi`` give the ISW term.
    """

    s_noisw, s_j1, s_j2, phi, emk = (
        channels[..., i, :, :] for i in range(WEIGHTED_CHANNELS)
    )
    s_j0 = s_noisw + 2.0 * _grad_last(phi, jnp.asarray(tau)) * emk
    return jnp.stack([s_j0, s_j1, s_j2], axis=-3)


# =============================================================================
# The sources, kept by the Einstein-Boltzmann solve
# =============================================================================
#
# discoeb.solve_eb evaluates any quantity of its model at every save time from
# the dense-output state. The kernel keeps the sources and returns six numbers
# per save instead of the full state, and the projection continues on the
# device.


SOURCE_KEEP = ("m0", "m1", "m2", "phi", "opacity", "kappa", "tau")
"""What :func:`solve_sources` keeps at every save, in channel order.

The three unweighted CAMB-form sources without ISW, the Weyl potential, the
opacity ``kappa'``, the optical depth ``kappa`` and the conformal time
``tau``: the solve integrates in the scale factor, and ``tau`` is a state
whose value today is the conformal age. It leaves out ``phi'``
on purpose. Late-time ``phi'`` is a small residual of large terms that cancel,
so the analytic derivative amplifies the solver's state error. Differencing
saved potentials cancels that error, which :func:`cmb_sources` does."""


def solve_sources(cosmologies, k_values, a_save, *, inputs=None, **solve_kwargs):
    """Solve a batch and return its source channels, ``values`` of ``(n_cosmo, 7, n_k, n_save)``.

    ``cosmologies`` is one DISCO-EB cosmology or a list of one model's,
    ``[discoeb.LCDM(omega_b=..., ...), ...]``. Runs one :func:`discoeb.solve_eb` launch
    that keeps :data:`SOURCE_KEEP` at the scale factors ``a_save``, from
    ``discoeb.A_START`` to 1. The launch uses
    :func:`polarization_weights` unless ``solve_kwargs`` has
    ``error_weights``. Pass ``inputs``, ``{name: values}`` of DISCO-EB's
    parameter-row columns, to differentiate with respect to them (:func:`~discocmb.cmb_power_spectra`).
    """

    batch = as_cosmologies(cosmologies)
    if solve_kwargs.get("error_weights") is None:
        solve_kwargs["error_weights"] = polarization_weights(type(batch[0]))
    return eb.solve_eb(
        batch,
        k_values,
        a_save,
        keep=SOURCE_KEEP,
        extra=(LineOfSightSources,),
        inputs=inputs,
        **solve_kwargs,
    )
