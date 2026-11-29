"""The operators a grid fixes: Bessel tables, the lensing potential's projection and the splines onto every multipole.

Each depends on the fiducial's grid only, so :meth:`~discocmb.Grid.from_fiducial`
builds them once and every batch reads them.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from .._numerics import Spline, array_cache, every_ell, trapezoid_weights

K_LATE, Z_LATE = 0.02, 40.0
"""Modes above ``K_LATE`` (a cosine taper to ``2 K_LATE``) keep their sources until ``Z_LATE`` only.

The save grid is tens to hundreds of Mpc apart after recombination. A mode
with ``k chi >> l`` oscillates many times between two saves there, and its
late sources, which cancel along the line of sight, alias into ``Theta_l``
instead: the Doppler source of a reionization at ``z = 10.4`` put 2 percent
into TT at ``l = 2500``. What reionization and the late ISW effect add lies
at ``l < 100``, ``k < 0.01 / Mpc``."""

K_CHUNK = 256
"""Quadrature modes per chunk of the Bessel tables."""

A_VISIBLE = 5.5e-4
"""Scale factor before which no source is visible: ``exp(-kappa) < e^-100``."""


def _bessel_row(ell: int, n_x: int, dx: float) -> np.ndarray:
    """Return ``j_ell`` sampled on the uniform grid ``x = 0, dx, ..., dx (n_x-1)``.

    ``j_ell(x)`` is exponentially small below its turning point ``x ~ ell``, so
    the row stays zero up to ``ell - 4 ell^{1/3}``.
    """

    x = np.linspace(0.0, dx * (n_x - 1), n_x)
    x_safe = np.where(x > 1.0e-30, x, 1.0)
    pref = np.where(x > 1.0e-30, np.sqrt(np.pi / (2.0 * x_safe)), 0.0)
    values = np.zeros_like(x)
    x_min = max(0.0, float(ell) - 4.0 * float(ell) ** (1.0 / 3.0))
    start = max(0, int(x_min / dx) - 1)
    values[start:] = pref[start:] * special.jv(float(ell) + 0.5, x[start:])
    if ell == 0:
        values[0] = 1.0
    return values


@array_cache
def _bessel_tables(ell_arr, x_max, dx):
    """Return uniform tables of ``j_ell``, ``j_{ell+1}`` and ``j_ell / x^2`` up to ``x_max``, on the host.

    The cache keeps them in host memory, so grid sets that share the
    multipoles and the range of ``x`` share the rows without pinning device
    memory.
    """

    n_x = int(np.ceil(x_max / dx)) + 2
    unique = [int(ell) for ell in np.unique(np.concatenate([ell_arr, ell_arr + 1]))]
    # Each row takes a few hundred thousand calls to scipy's j_nu, which
    # releases the GIL, so compute the rows on every core (85 s on one).
    # j_l / x^2 reuses the j_l row.
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = dict(
            zip(unique, pool.map(lambda ell: _bessel_row(ell, n_x, dx), unique))
        )
    return (
        1.0 / dx,
        n_x,
        np.stack([rows[int(ell)] for ell in ell_arr]),
        np.stack([rows[int(ell) + 1] for ell in ell_arr]),
        np.stack([_over_x2(rows[int(ell)], int(ell), n_x, dx) for ell in ell_arr]),
    )


def _over_x2(row: np.ndarray, ell: int, n_x: int, dx: float) -> np.ndarray:
    """Return the E-mode kernel ``j_ell(x) / x^2`` from the ``j_ell`` row.

    It is smooth through ``x = 0`` (``1/15`` for ``ell = 2``, zero above), so
    it interpolates well where dividing ``j_ell`` afterwards would not.
    """

    x = np.linspace(0.0, dx * (n_x - 1), n_x)
    x_safe = np.where(x > 1.0e-30, x, 1.0)
    values = row / x_safe**2
    values[0] = 1.0 / 15.0 if ell == 2 else 0.0
    return values


def _uniform_stencil(x, inv_dx, n_x):
    """Return ``(idx, frac)`` for linear interpolation at ``x`` in a table that starts at ``x = 0``.

    Every table on the same ``x`` can reuse them: ``(1 - frac) vals[idx] + frac vals[idx + 1]``.
    """

    u = x * inv_dx
    idx = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, n_x - 2)
    return idx, jnp.clip(u - idx, 0.0, 1.0)


@jax.jit
def k_band(ells, k, chi_max, chi_star):
    """Return the ``(n_ell, n_k)`` mask of wave modes that project onto each multipole.

    ``j_l(x)`` is exponentially small below its turning point, so modes with
    ``k chi_max < l - 4 l^{1/3}`` add nothing. Modes far above ``k ~ l /
    chi_star`` add only fast-oscillating tails that the grid cannot resolve,
    which means aliasing noise. Without the upper cut the damping tail comes
    out several percent high (6 percent at ``l = 500``).

    With a batch of ``chi_star``, ``(n_c,)``, the mask becomes ``(n_c, n_ell,
    n_k)``.
    """

    ells = ells[:, None]
    chi_star = jnp.asarray(chi_star)[..., None, None]
    k_lo = jnp.maximum(0.0, ells - 4.0 * ells ** (1.0 / 3.0)) / chi_max
    k_hi = (ells + 2500.0) / chi_star
    return (k[None, :] >= k_lo) & (k[None, :] <= k_hi)


def projection_tables(ells, k_fine, tau_save, tau0_ref, dtype=jnp.float32):
    """Return ``(bessel, bessel_e)``, the line-of-sight projection's tables on the shared grid.

    ``bessel`` is the ``(n_k_fine, n_ell, 3, n_chi)`` table of ``j_l``,
    ``j_l'`` and ``j_l''`` at ``x = k chi``, with ``chi = tau0_ref -
    tau_save`` and the trapezoid weights of the ``tau`` integral folded in.
    For the three shifted, refined source channels ``A``,

        ``Theta_l(k) = sum_s sum_j A[s, k, j] bessel[k, l, s, j]``

    ``bessel_e`` is the ``(n_k_fine, n_ell, n_chi)`` table of
    ``sqrt((l+2)!/(l-2)!) j_l(x) / x^2`` with the same weights, for the third
    channel only. The layout is the operand layout of the contraction in
    :func:`~discocmb.transfer.project`. With ``(n_ell, 3, n_k_fine, n_chi)``
    XLA transposed the table, gigabytes at these grid, on every call.
    """

    ells = np.asarray(ells, dtype=np.int64)
    k_fine = np.asarray(k_fine, dtype=np.float64)
    tau_save = np.asarray(tau_save, dtype=np.float64)
    chi = tau0_ref - tau_save
    x = jnp.asarray(k_fine)[:, None] * jnp.asarray(chi)[None, :]
    # round x_max up so nearby grids share one table
    x_max = float(np.max(k_fine) * np.max(chi)) + 2.0
    inv_dx, n_x, jl_tab, jl1_tab, jlx2_tab = _bessel_tables(
        ells, float(np.ceil(x_max / 250.0) * 250.0), 0.03
    )
    weights = jnp.asarray(trapezoid_weights(tau_save))
    # every multipole and table shares x, so interpolate it once
    idx, frac = _uniform_stencil(x, inv_dx, n_x)
    inv_x = jnp.where(x > 1.0e-30, 1.0 / jnp.where(x > 1.0e-30, x, 1.0), 0.0)

    def interpolate(vals):
        vals = jnp.asarray(vals)
        return (1.0 - frac) * vals[idx] + frac * vals[idx + 1]

    def rows(i, ell):
        jl = interpolate(jl_tab[i])
        jl1 = interpolate(jl1_tab[i])
        jld = ell * inv_x * jl - jl1
        jldd = -2.0 * inv_x * jld + (ell * (ell + 1.0) * inv_x * inv_x - 1.0) * jl
        return jnp.stack([jl, jld, jldd]) * weights

    def row_e(i, ell):
        prefactor = math.sqrt((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))
        return interpolate(jlx2_tab[i]) * (prefactor * weights)

    bessel = jnp.stack(
        [
            jnp.transpose(rows(i, float(ell)), (1, 0, 2)).astype(dtype)
            for i, ell in enumerate(ells)
        ],
        axis=1,
    )
    bessel_e = jnp.stack(
        [row_e(i, float(ell)).astype(dtype) for i, ell in enumerate(ells)], axis=1
    )

    return bessel, bessel_e


def late_taper(k_fine, a_save, dtype=jnp.float32):
    """Return the ``(n_k_fine, n_save)`` weights of the refined sources: one, but zero after :data:`Z_LATE` above ``2 K_LATE``."""

    late = jnp.asarray(np.asarray(a_save) > 1.0 / (1.0 + Z_LATE))
    taper = 0.5 * (
        1.0
        + jnp.cos(
            jnp.pi
            * jnp.clip(jnp.log(jnp.asarray(k_fine) / K_LATE) / jnp.log(2.0), 0.0, 1.0)
        )
    )
    return jnp.where(late[None, :], taper[:, None], 1.0).astype(dtype)


def spans(ells, k_fine, a_save, chi_max, chi_star):
    """Return chunks ``(f0, f1, t0, t1, l0, l1)`` of the quadrature modes, with the saves and multipoles each needs.

    No source is visible before :data:`A_VISIBLE` (the optical depth to
    today is above a hundred there), so no chunk holds earlier saves. The
    modes from ``2 K_LATE`` on have their sources cut after :data:`Z_LATE`, so
    their chunks end at the last save before it. Most saves are late ones,
    for the lensing potential: this leaves the projection 40 percent of the
    products of the full ``(mode, save)`` grid.

    The integral over ``k`` reads a multipole's transfer function on its
    band of modes only (:func:`k_band`), so a chunk holds the multipoles
    ``l0:l1`` whose band reaches one of its modes, none if no band does.
    """

    a_save = np.asarray(a_save)
    t_first = int(np.searchsorted(a_save, A_VISIBLE))
    t_late = int(np.searchsorted(a_save, 1.0 / (1.0 + Z_LATE), side="right"))
    f_split = int(np.searchsorted(k_fine, 2.0 * K_LATE))
    chunks = [
        (f0, min(f0 + K_CHUNK, f_split), t_first, len(a_save))
        for f0 in range(0, f_split, K_CHUNK)
    ]
    chunks += [
        (f0, min(f0 + K_CHUNK, len(k_fine)), t_first, t_late)
        for f0 in range(f_split, len(k_fine), K_CHUNK)
    ]
    band = np.asarray(
        k_band(
            np.asarray(ells, dtype=np.float64), np.asarray(k_fine), chi_max, chi_star
        )
    )  # (l, f)
    out = []
    for f0, f1, t0, t1 in chunks:
        used = np.flatnonzero(band[:, f0:f1].any(axis=1))
        # modes beyond every multipole's band, which a short list of ells leaves
        l0, l1 = (int(used[0]), int(used[-1]) + 1) if len(used) else (0, 0)
        out.append((f0, f1, t0, t1, l0, l1))
    return tuple(out)


def exact_lensing_operator(ells, k_values, tau_save, tau0_ref, dtype=jnp.float32):
    """Return the ``(n_ell, n_k, n_chi)`` table of ``j_l(k chi)`` times the ``chi`` trapezoid weights.

    ``chi = tau0_ref - tau_save`` is the shared comoving-distance grid.
    :func:`~discocmb.transfer.lensing_transfer` applies each cosmology's
    lensing kernel.
    """

    ells = np.asarray(ells, dtype=np.int64)
    k_values = np.asarray(k_values, dtype=np.float64)
    tau_save = np.asarray(tau_save, dtype=np.float64)
    chi = tau0_ref - tau_save
    weights = trapezoid_weights(chi)
    x = k_values[:, None] * chi[None, :]
    table = np.stack([special.spherical_jn(int(ell), x) * weights for ell in ells])
    return jnp.asarray(table, dtype=dtype)


def limber_k(ells, chi):
    """Return ``k_chi = (l + 1/2) / chi``, ``(n_ell, n_chi)``, the Limber wave number at ``chi``.

    Points with ``chi <= 0`` use a distance of 1. They carry no weight.
    """

    chi = np.asarray(chi, dtype=np.float64)
    chi_safe = np.where(chi > 0.0, chi, 1.0)
    return (np.asarray(ells, dtype=np.float64)[:, None] + 0.5) / chi_safe[None, :]


class LimberWeights(NamedTuple):
    """The Limber integral's spline weights, a window of the modes per multipole and distance.

    ``start`` ``(n_ell, n_chi)`` is each window's first mode and ``weights``
    ``(n_ell, width, n_chi)`` its weights, mode ``start + m`` for row ``m``
    (:func:`limber_spline`).
    """

    start: jax.Array
    weights: jax.Array


LIMBER_BAND_TOLERANCE = 1.0e-7
"""What the windows of :class:`LimberWeights` leave out of a row: at most
this fraction of its largest weight, single-precision rounding."""


def limber_spline(
    ells, k_values, chi, dtype=jnp.float32, tolerance=LIMBER_BAND_TOLERANCE
):
    """Return the cubic spline weights in ``ln k`` from the modes to ``k = (l + 1/2) / chi``, a :class:`LimberWeights`.

    Targets outside the modes get zero weight. A natural spline's weights
    fall off geometrically away from the target's interval, so a window of
    the modes about it holds every weight larger than ``tolerance`` of the
    largest. The windows share one width, and the Limber sum reads that many
    modes per point in place of every mode. As a dense ``(n_ell, n_chi,
    n_k)`` product batched over ``chi`` it read the source across the modes,
    4.6 ms of a batch of 128 cosmologies.
    """

    k_values = np.asarray(k_values, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    target = limber_k(ells, chi)
    inside = (chi > 0.0)[None, :] & (target >= k_values[0]) & (target <= k_values[-1])
    lnk_t = jnp.log(jnp.asarray(np.where(inside, target, k_values[0])))
    weights = Spline(jnp.log(jnp.asarray(k_values)), jnp.eye(len(k_values))).evaluate(
        lnk_t.ravel()
    )
    dense = np.asarray(weights).reshape(len(ells), len(chi), len(k_values))
    return _limber_band(dense * inside[..., None], tolerance, dtype)


def _limber_band(dense, tolerance, dtype):
    """The windows of ``dense`` ``(n_ell, n_chi, n_k)``, each the shortest that leaves out at most ``tolerance`` of its row's largest weight."""

    n_k = dense.shape[-1]
    size = np.abs(dense)
    largest = size.max(axis=-1, keepdims=True)
    allowed = 0.5 * tolerance * largest
    # first mode whose weights from the left exceed the allowance, last from the right
    left = np.argmax(np.cumsum(size, axis=-1) > allowed, axis=-1)
    right = n_k - 1 - np.argmax(np.cumsum(size[..., ::-1], axis=-1) > allowed, axis=-1)
    live = largest[..., 0] > 0.0
    width = int(np.max(np.where(live, right - left + 1, 1)))
    start = np.clip(np.where(live, left, 0), 0, n_k - width)
    band = np.take_along_axis(dense, start[..., None] + np.arange(width), axis=-1)
    return LimberWeights(
        jnp.asarray(start, dtype=jnp.int32),
        jnp.asarray(np.moveaxis(band, -1, 1), dtype=dtype),
    )


def every_ell_matrix(ells, lmax: int, power: int = 1):
    """Return the ``(n_ell, lmax + 1)`` matrix of :func:`~discocmb._numerics.every_ell`: samples at ``ells`` to every multipole.

    The spline is linear in the samples, so one matrix product replaces a
    tridiagonal solve per call, a host-driven loop of a few hundred tiny
    kernels.
    """

    return jnp.asarray(every_ell(ells, np.eye(len(ells)), lmax, power=power))
