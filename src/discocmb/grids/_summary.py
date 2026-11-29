"""The scales that shape the grid, from one trajectory of the source kernel."""

from __future__ import annotations

import functools

import discoeb as eb
import numpy as np
from discoeb import A_START, H100
from scipy import integrate

from .._cosmology import cosmology_of
from ..sources._channels import visibility
from ..sources._component import LineOfSightSources, error_weights

SUMMARY_GRID = 2048
"""Points of the uniform ``log tau`` grid that the grid summary samples the opacity on."""

Z_REION_SEARCH_MAX = 30.0
"""Redshift below which to look for a reionization bump in the visibility."""


def _rho_a4(a, omega_g, omega_ur, omega_c, omega_b, omega_de):
    """Return ``rho a^4`` in units of ``omega``, so that ``a' = H100 sqrt(rho a^4)``."""

    return omega_g + omega_ur + (omega_c + omega_b) * a + omega_de * a**4


def _dtau_da(a, *dens):
    """Return ``dtau/da = 1 / a'``."""

    return 1.0 / (H100 * np.sqrt(_rho_a4(a, *dens)))


SUMMARY_K = 1.0e-3
"""Wave mode (Mpc^-1) of the single trajectory the grid summary reads the opacity from."""


@functools.lru_cache(maxsize=64)
def _kernel_thermal_history(
    cosmology, model, n_grid: int = SUMMARY_GRID, n_save: int = 1000
):
    """Return ``(tau, a, opacity)`` of the fiducial on ``n_grid`` logarithmic points of the scale factor.

    One trajectory of the spectra's solve (:attr:`~discocmb.LineOfSightSources.keep`)
    records the opacity ``kappa'``, reionization included, and the conformal
    time, whose last value is the conformal age. It reuses the spectra's
    kernel, so nothing new compiles. The kernel's save grid has ``n_save`` points and
    always starts at ``A_START``, so the loop reads ``n_save - 1`` points
    per launch.
    """

    a_grid = np.geomspace(A_START, 1.0, n_grid)
    tau, opacity = np.empty(n_grid), np.empty(n_grid)
    # the launch's own first save is the grid's first point
    for c0 in range(1, n_grid, n_save - 1):
        chunk = a_grid[c0 : c0 + n_save - 1]
        saves = np.full(n_save, chunk[-1])
        saves[0] = A_START
        saves[1 : 1 + len(chunk)] = chunk
        # nudge the repeated points past the chunk so they strictly increase
        saves[1 + len(chunk) :] *= 1.0 + np.arange(1, n_save - len(chunk)) * 1.0e-9
        values = eb.solve_eb(
            cosmology_of(cosmology, model),
            np.asarray([SUMMARY_K]),
            saves,
            extra=(LineOfSightSources,),
            keep=[LineOfSightSources.keep],
            error_weights=error_weights(model),
        )
        channels = np.asarray(values[0, :, 0, :])  # (7, n_save)
        opacity[0], tau[0] = channels[4, 0], channels[6, 0]
        opacity[c0 : c0 + len(chunk)] = channels[4, 1 : 1 + len(chunk)]
        tau[c0 : c0 + len(chunk)] = channels[6, 1 : 1 + len(chunk)]
    return tau, a_grid, opacity


@functools.lru_cache(maxsize=4096)
def _grid_summary(cosmology, model) -> dict[str, float]:
    """Return the scales that shape the ``k`` and ``tau`` grid.

    ``tau_star`` is the visibility peak and ``delta_tau_rec`` its Gaussian
    width. ``r_s``, the sound horizon at recombination, sets the acoustic
    period in ``k``, and the Silk damping wavenumber ``k_D`` sets the
    envelope.
    """

    own = eb.derived_parameters(cosmology_of(cosmology, model))
    dens = tuple(
        float(own[name][0])
        for name in ("omega_g", "omega_ur", "omega_c", "omega_b", "omega_de")
    )
    tau_grid, a_vals, opacity = _kernel_thermal_history(cosmology, model)
    tau0 = float(tau_grid[-1])

    _, vis, _ = visibility(tau_grid, opacity, tau_grid, float(tau0))
    peak = int(np.argmax(vis))
    tau_star = float(tau_grid[peak])
    a_star = float(a_vals[peak])

    half = 0.5 * float(vis[peak])
    left = float(np.interp(half, vis[: peak + 1], tau_grid[: peak + 1]))
    right = float(np.interp(half, vis[peak:][::-1], tau_grid[peak:][::-1]))
    delta_tau_rec = max((right - left) / (2.0 * np.sqrt(2.0 * np.log(2.0))), 1.0)

    omega_g, omega_ur, omega_c, omega_b, _ = dens
    tau_eq = float(
        np.interp((omega_g + omega_ur) / (omega_c + omega_b), a_vals, tau_grid)
    )

    # Comoving sound horizon r_s = int c_s dtau = int_0^{a_star} da / (a' sqrt(3(1+R))),
    # with a' = H100 sqrt(rho a^4) and R = 3 rho_b / (4 rho_g).
    def sound_integrand(ap):
        r = 0.75 * omega_b * ap / omega_g
        return 1.0 / (H100 * np.sqrt(3.0 * _rho_a4(ap, *dens) * (1.0 + r)))

    r_s = float(integrate.quad(sound_integrand, 0.0, a_star, limit=200)[0])

    # Silk damping scale from the photon diffusion length.
    a_silk = np.linspace(max(float(a_vals[0]), 1.0e-8), a_star, 5000)
    opacity_silk = np.maximum(np.interp(a_silk, a_vals, opacity), 1.0e-30)
    r = 0.75 * omega_b * a_silk / omega_g
    integrand_d = (
        (r**2 + 16.0 * (1.0 + r) / 15.0)
        / (6.0 * (1.0 + r) ** 2 * opacity_silk)
        * _dtau_da(a_silk, *dens)
    )
    k_D = float(1.0 / np.sqrt(np.trapezoid(integrand_d, a_silk)))

    # Find the reionization bump in the visibility when z_re > 0. Without
    # one, fall back to a broad late-time bump for the save grid's weight.
    post_rec = a_vals > 1.0 / (1.0 + Z_REION_SEARCH_MAX)
    if np.any(post_rec) and np.max(np.where(post_rec, vis, 0.0)) > 1.0e-3 * vis[peak]:
        reion_idx = int(np.argmax(np.where(post_rec, vis, 0.0)))
        tau_reion = float(tau_grid[reion_idx])
        delta_tau_reion = max(0.03 * tau0, 80.0)
    else:
        tau_reion = 0.6 * tau0
        delta_tau_reion = 0.05 * tau0

    out = {
        "tau0": float(tau0),
        "tau_start": float(tau_grid[0]),
        "tau_eq": tau_eq,
        "tau_star": tau_star,
        "delta_tau_rec": delta_tau_rec,
        "tau_reion": tau_reion,
        "delta_tau_reion": delta_tau_reion,
        "r_s": r_s,
        "k_D": k_D,
    }
    return out
