"""The visibility, and the visibility weighting of the sources the solve kept."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

_WEIGHTED_CHANNELS = 5  # S_noisw, S_j1, S_j2, phi, exp(-kappa)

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

    ``channels`` is :func:`discoeb.solve_eb`'s ``(n_cosmo, 7, n_k, n_save)``
    of :attr:`~discocmb.LineOfSightSources.keep`, the last save today. The
    optical depth to today is ``kappa(tau_0) - kappa(tau)``, with
    ``kappa(tau_0)`` read at the last save. The large early-time part
    cancels in the difference, so ``exp(-kappa)`` keeps the accuracy of the
    kernel's increments.
    """

    m0, m1, m2, phi = (channels[:, i] for i in range(4))
    # The opacity and the optical depth are the background's, the same in every
    # mode, so the first mode's give the visibility once per cosmology and save.
    kappa_prime, kappa = channels[:, 4, :1], channels[:, 5, :1]
    emk = jnp.exp(-(kappa[:, :, -1:] - kappa))
    g = kappa_prime * emk
    return jnp.stack(
        [g * m0, g * m1, g * m2, phi, jnp.broadcast_to(emk, m0.shape)], axis=1
    )


def cmb_sources(channels, tau):
    """Return ``(S, S_j1, S_j2)`` as ``(..., 3, n_k, n_tau)`` from the weighted channels.

    ``channels`` is ``(..., 5, n_k, n_tau)`` and ``tau`` their conformal
    times, broadcastable against the last two axes. Centered differences of
    ``phi`` give the ISW term.
    """

    s_noisw, s_j1, s_j2, phi, emk = (
        channels[..., i, :, :] for i in range(_WEIGHTED_CHANNELS)
    )
    s_j0 = s_noisw + 2.0 * _grad_last(phi, jnp.asarray(tau)) * emk
    return jnp.stack([s_j0, s_j1, s_j2], axis=-3)
