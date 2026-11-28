"""The unlensed spectra and the lensing potential's from the transfer functions and ``P_R(k)``."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .._numerics import trapezoid_weights
from ..transfer import TransferGrids, Transfers


class Spectra(NamedTuple):
    """Temperature, cross and E-mode spectra.

    Each field is an array over the multipoles, with a leading batch axis when
    it comes from :func:`~discocmb.cmb_power_spectra`. It
    behaves like any tuple, so ``jnp.stack(spectra)`` gives ``(3, ...)`` in the
    order ``tt, te, ee``.
    """

    tt: jax.Array
    te: jax.Array
    ee: jax.Array


def primordial_spectrum(k, n_s, A_s, k_pivot):
    """Return ``P_R(k) = A_s (k / k_pivot)^(n_s - 1)`` of shape ``(n_c, *k.shape)``.

    ``n_s`` and ``A_s`` are ``(n_c,)``, and ``k`` can have any shape.
    """

    batch = (slice(None),) + (None,) * jnp.ndim(k)
    return A_s[batch] * (k / k_pivot) ** (n_s[batch] - 1.0)


@jax.jit
def cl_integral(theta, lnk_weights, n_s, A_s, k_pivot, k_fine, theta2=None):
    """Return ``C_l = 4 pi int dln k P_R(k) Theta_l(k) Theta2_l(k)``.

    ``theta`` is ``(n_c, n_ell, n_k_fine)``. Without ``theta2`` this gives the
    auto spectrum of ``theta``, with it the cross spectrum.
    """

    primordial = primordial_spectrum(k_fine, n_s, A_s, k_pivot)
    product = theta**2 if theta2 is None else theta * theta2
    return 4.0 * jnp.pi * jnp.einsum("clf,cf,f->cl", product, primordial, lnk_weights)


def cl_triplet(theta, theta_e, lnk_weights, n_s, A_s, k_pivot, k_fine) -> Spectra:
    """Return the :class:`Spectra` of the transfer functions from :func:`~discocmb.transfer.project`."""

    args = (lnk_weights, n_s, A_s, k_pivot, k_fine)
    return Spectra(
        cl_integral(theta, *args),
        cl_integral(theta, *args, theta2=theta_e),
        cl_integral(theta_e, *args),
    )


def to_dl(cl, ells, T_cmb):
    """Return ``D_l = l(l+1) C_l / 2pi`` in ``muK^2``."""

    ell = jnp.asarray(ells, dtype=jnp.float64)
    return ell * (ell + 1.0) * jnp.asarray(cl) / (2.0 * jnp.pi) * T_cmb**2 * 1.0e12


@jax.jit
def unlensed_spectra(transfer: Transfers, tgrids: TransferGrids, n_s, A_s):
    """Return ``(C_l, D_l, C_l^{psi psi} or None)`` of a :class:`~discocmb.transfer.Transfers`.

    ``n_s`` and ``A_s`` are ``(n_c,)`` and set ``P_R = A_s (k / k_pivot)^(n_s - 1)``.
    """

    cl = cl_triplet(
        transfer.theta,
        transfer.theta_e,
        tgrids.lnk_weights,
        n_s,
        A_s,
        tgrids.k_pivot,
        tgrids.k_fine,
    )
    ells_d = jnp.asarray(tgrids.ells, dtype=jnp.float64)
    dl = Spectra(*(to_dl(c, ells_d, transfer.T_cmb[:, None]) for c in cl))
    if transfer.theta_psi is None:
        return cl, dl, None
    cl_pp = lensing_potential_spectrum(
        transfer.theta_psi,
        transfer.limber,
        tgrids.k_values,
        primordial_spectrum(tgrids.k_values, n_s, A_s, tgrids.k_pivot),
        primordial_spectrum(tgrids.k_limber, n_s, A_s, tgrids.k_pivot),
    )
    return cl, dl, cl_pp


@jax.jit
def lensing_potential_spectrum(theta_psi, limber, k_values, p_k, p_chi):
    """Return ``C_l^{psi psi}``, ``(n_c, n_ell_exact + n_ell_limber)``, from :func:`~discocmb.transfer.lensing_transfer`.

    ``p_k`` is ``P_R`` at the solved modes ``k_values``, ``(n_c, n_k)``, and
    ``p_chi`` at the Limber wave numbers ``k_chi``, ``(n_c, n_ell_limber,
    n_chi)``: any primordial spectrum, a power law
    (:func:`primordial_spectrum`) or not.
    """

    # Exact projection: C_l = 4 pi int dln k P_R(k) Theta_l(k)^2.
    w = trapezoid_weights(jnp.log(k_values), jnp)
    cl_exact = 4.0 * jnp.pi * jnp.einsum("clk,ck,k->cl", theta_psi**2, p_k, w)
    # Limber: C_l = 2 pi^2 int dchi S(k_chi, chi)^2 P_R(k_chi) / (k_chi^3 chi^2), k_chi = (l + 1/2) / chi.
    cl_limber = 2.0 * jnp.pi**2 * jnp.sum(limber * p_chi, axis=-1)
    return jnp.concatenate([cl_exact, cl_limber], axis=1)


def weighted_spectra(theta, theta_e, band, scale, weight):
    """Return ``4 pi scale^2 sum_f weight X_l Y_l`` for ``XY = TT, TE, EE``, ``(n_c, n_ell)`` each.

    ``theta`` and ``theta_e`` are :func:`~discocmb.transfer.stretched_projection`'s
    ``(n_f, n_ell, n_c)`` transfer functions and ``weight`` is ``(n_c, n_f)``.
    With ``weight = P_R(k) dln k`` these are ``C_l = 4 pi int dln k P_R(k)
    X_l(k) Y_l(k)`` at the nodes, over the modes of ``band`` ``(n_ell,
    n_f)``.

    The products and the sum over the modes run in single precision on the
    ``(f, l, c)`` arrays as they come: in double, after a transpose, the
    three integrals were 12 ms of a batch of 128.
    """

    weight = weight.astype(theta.dtype)  # (c, f)
    mask = jnp.asarray(band, theta.dtype).T  # (f, l)
    weighted = theta * mask[:, :, None]
    weighted_e = theta_e * mask[:, :, None]
    factor = 4.0 * jnp.pi * scale[:, None] ** 2
    tt = (
        jnp.einsum("flc,flc,cf->cl", weighted, theta, weight).astype(jnp.float64)
        * factor
    )
    te = (
        jnp.einsum("flc,flc,cf->cl", weighted, theta_e, weight).astype(jnp.float64)
        * factor
    )
    ee = (
        jnp.einsum("flc,flc,cf->cl", weighted_e, theta_e, weight).astype(jnp.float64)
        * factor
    )
    return tt, te, ee
