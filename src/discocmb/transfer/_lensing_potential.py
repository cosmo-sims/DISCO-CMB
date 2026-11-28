"""The lensing potential's transfer function from the saved Weyl potential: exact below ``LIMBER_LMIN``, Limber above."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from .._numerics import Spline, array_cache, trapezoid_weights
from ._resample import resample


def exact_lensing_operator(ells, k_values, tau_save, tau0_ref, dtype=jnp.float32):
    """Return the ``(n_ell, n_k, n_chi)`` table of ``j_l(k chi)`` times the ``chi`` trapezoid weights.

    ``chi = tau0_ref - tau_save`` is the shared comoving-distance grid.
    :func:`lensing_transfer` applies each cosmology's lensing
    kernel. SciPy builds the table on the host in about a second for 60
    multipoles and 128 modes.
    """

    ells = np.asarray(ells, dtype=np.int64)
    k_values = np.asarray(k_values, dtype=np.float64)
    tau_save = np.asarray(tau_save, dtype=np.float64)
    chi = tau0_ref - tau_save
    weights = trapezoid_weights(chi)
    x = k_values[:, None] * chi[None, :]
    table = np.stack([special.spherical_jn(int(ell), x) * weights for ell in ells])
    return jnp.asarray(table, dtype=dtype)


LIMBER_LMIN = 200
"""First multipole of the lensing potential to use the Limber approximation.

The exact integral needs the save grid to resolve ``j_l(k chi)`` along the
full line of sight, but the grid is coarse at late times. The Limber
integrand is smooth in ``chi``. Against CLASS the exact projection agrees to
0.2 percent below ``l ~ 300`` and Limber to 0.3 percent above ``l ~ 200``.
"""


def limber_k(ells, chi):
    """Return ``k_chi = (l + 1/2) / chi``, ``(n_ell, n_chi)``, the Limber wave number at ``chi``.

    Points with ``chi <= 0`` use a distance of 1. They carry no weight.
    """

    chi = np.asarray(chi, dtype=np.float64)
    chi_safe = np.where(chi > 0.0, chi, 1.0)
    return (np.asarray(ells, dtype=np.float64)[:, None] + 0.5) / chi_safe[None, :]


def limber_spline(ells, k_values, chi):
    """Return ``(n_ell, n_chi, n_k)`` cubic spline weights in ``ln k`` from the modes to ``k = (l + 1/2) / chi``.

    Targets outside the solved modes get zero weight.
    """

    k_values = np.asarray(k_values, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    target = limber_k(ells, chi)
    inside = (chi > 0.0)[None, :] & (target >= k_values[0]) & (target <= k_values[-1])
    lnk_t = jnp.log(jnp.asarray(np.where(inside, target, k_values[0])))
    weights = Spline(jnp.log(jnp.asarray(k_values)), jnp.eye(len(k_values))).evaluate(
        lnk_t.ravel()
    )
    weights = (
        weights.reshape(len(ells), len(chi), len(k_values))
        * jnp.asarray(inside)[..., None]
    )
    return weights.astype(jnp.float32)


def _lensing_kernel(chi, chi_star):
    chi_s = chi_star[:, None]
    return jnp.where(
        (chi > 0.0) & (chi < chi_s),
        (chi_s - chi) / jnp.where(chi > 0.0, chi, 1.0) / chi_s,
        0.0,
    )


@jax.jit
def lensing_transfer(
    phi,
    shift_idx,
    shift_w,
    chi,
    chi_star,
    operator,
    limber_weights,
    k_chi,
):
    """Return ``(theta_psi, limber)``, the part of ``C_l^{psi psi}`` before ``P_R(k)``.

    Inputs:

    * ``phi``: the Weyl potential channel ``(n_c, n_k, n_tau)``.
    * ``shift_idx``, ``shift_w``: each cosmology's stencil onto the shared
      ``chi`` grid (:func:`~discocmb.transfer.resample_stencil`).
    * ``chi``: the shared grid ``(n_chi,)``.
    * ``chi_star``: distance to each visibility peak ``(n_c,)``.
    * ``operator``: :func:`exact_lensing_operator` for the exact multipoles.
    * ``limber_weights``, ``k_chi``: :func:`limber_spline` and
      :func:`limber_k` for the Limber multipoles.

    ``theta_psi`` is the exact transfer function ``Theta_l(k)`` at the solved
    modes, ``(n_c, n_ell_exact, n_k)``. ``limber`` is the Limber integrand
    ``S(k_chi, chi)^2 dchi / (k_chi^3 chi^2)``, ``(n_c, n_ell_limber,
    n_chi)``, zero where ``chi <= 0``.
    :func:`lensing_potential_spectrum` multiplies both by ``P_R``.
    """

    hi = jax.lax.Precision.HIGHEST
    shifted = resample(phi, shift_idx, shift_w)  # (c, k, chi)
    kernel = _lensing_kernel(chi, chi_star)
    source = -2.0 * kernel[:, None, :] * shifted  # (c, k, chi)
    theta = jnp.einsum(
        "ckj,lkj->clk", source.astype(operator.dtype), operator, precision=hi
    ).astype(jnp.float64)
    source_at = jnp.einsum(
        "ljk,ckj->clj", limber_weights, source.astype(jnp.float32), precision=hi
    ).astype(jnp.float64)
    chi_safe = jnp.where(chi > 0.0, chi, 1.0)
    dchi = trapezoid_weights(chi, jnp)
    limber = jnp.where(
        chi > 0.0,
        source_at**2 / (k_chi[None] ** 3 * chi_safe[None, None] ** 2) * dchi,
        0.0,
    )
    return theta, limber


@array_cache
def lensing_operators(ells, k_sorted, tau_save, tau0_ref, dtype):
    """Return the exact table, the Limber weights and the Limber ``k_chi``, cached per grid set.

    Multipoles below :data:`LIMBER_LMIN` use the exact projection, the rest
    Limber. ``ells`` must be sorted, and every array must be a NumPy array
    because the cache keys on them.
    """

    exact, limber = ells[ells < LIMBER_LMIN], ells[ells >= LIMBER_LMIN]
    chi = tau0_ref - tau_save
    return (
        exact_lensing_operator(exact, k_sorted, tau_save, tau0_ref, dtype),
        limber_spline(limber, k_sorted, chi),
        jnp.asarray(limber_k(limber, chi)),
    )
