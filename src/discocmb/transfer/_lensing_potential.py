"""The lensing potential's transfer function from the saved Weyl potential: exact at low ``l``, Limber above."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .._numerics import trapezoid_weights
from ._resample import resample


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
    * ``operator``: :func:`~discocmb.grids.exact_lensing_operator` for the
      exact multipoles.
    * ``limber_weights``, ``k_chi``: the banded weights of
      :func:`~discocmb.grids.limber_spline`
      and :func:`~discocmb.grids.limber_k` for the Limber multipoles.

    ``theta_psi`` is the exact transfer function ``Theta_l(k)`` at the solved
    modes, ``(n_c, n_ell_exact, n_k)``. ``limber`` is the Limber integrand
    ``S(k_chi, chi)^2 dchi / (k_chi^3 chi^2)``, ``(n_c, n_ell_limber,
    n_chi)``, zero where ``chi <= 0``.
    :func:`~discocmb.spectra.lensing_potential_spectrum` multiplies both by
    ``P_R``.
    """

    hi = jax.lax.Precision.HIGHEST
    shifted = resample(phi, shift_idx, shift_w)  # (c, k, chi)
    kernel = _lensing_kernel(chi, chi_star)
    source = -2.0 * kernel[:, None, :] * shifted  # (c, k, chi)
    theta = jnp.einsum(
        "ckj,lkj->clk", source.astype(operator.dtype), operator, precision=hi
    ).astype(jnp.float64)
    # The Limber sum reads each point's window of modes: (c, n_ell * width, chi).
    start, band = limber_weights
    n_ell, width, n_chi = band.shape
    rows = (start[:, None, :] + jnp.arange(width)[None, :, None]).reshape(-1, n_chi)
    picked = jnp.take_along_axis(
        source.astype(band.dtype),
        jnp.broadcast_to(rows[None], (source.shape[0],) + rows.shape),
        axis=1,
        mode="promise_in_bounds",
        wrap_negative_indices=False,
    )
    picked = picked.reshape(source.shape[0], n_ell, width, n_chi)
    source_at = jnp.sum(picked * band[None], axis=2).astype(jnp.float64)
    chi_safe = jnp.where(chi > 0.0, chi, 1.0)
    dchi = trapezoid_weights(chi, jnp)
    limber = jnp.where(
        chi > 0.0,
        source_at**2 / (k_chi[None] ** 3 * chi_safe[None, None] ** 2) * dchi,
        0.0,
    )
    return theta, limber
