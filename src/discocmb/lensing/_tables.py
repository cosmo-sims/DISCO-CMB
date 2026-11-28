"""The Gauss-Legendre nodes and Wigner d-functions of the lensing sums."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class LensingTables(NamedTuple):
    """Gauss-Legendre nodes and the Wigner d-functions on them, for :func:`lensed_spectra`.

    Each table holds ``d^l_{mm'}(beta)`` for ``l = 0..lmax`` on the nodes
    ``x = cos(beta)``, shape ``(lmax + 1, n)``. The name spells ``m m'``, with
    ``m`` standing for a minus sign. ``one_minus_d11`` is ``1 - d^l_11``,
    formed in double precision, for ``sigma^2(beta)`` without cancellation.
    The nodes are those with ``beta <= beta_max`` and ``weights`` carry the
    taper.
    """

    lmax: int
    x: jax.Array  # (n,) cos(beta)
    weights: jax.Array  # (n,) quadrature weight times the taper
    d00: jax.Array
    d11: jax.Array
    d1m1: jax.Array
    d2m2: jax.Array
    d22: jax.Array
    d13: jax.Array
    d04: jax.Array
    d3m3: jax.Array
    d4m4: jax.Array
    d20: jax.Array
    d1m3: jax.Array
    d2m4: jax.Array
    one_minus_d11: jax.Array


D_TABLES = (
    (0, 0),
    (1, 1),
    (1, -1),
    (2, -2),
    (2, 2),
    (1, 3),
    (0, 4),
    (3, -3),
    (4, -4),
    (2, 0),
    (1, -3),
    (2, -4),
)
"""``(m, m')`` of each d-function table in :class:`LensingTables`, in field order."""


def _wigner_d_start(m, mp, x):
    """Return ``d^j_{m m'}(beta)`` at the lowest ``j = max(|m|, |m'|)`` from the closed form.

    ``d^j_{j mu} = sqrt((2j)! / ((j+mu)! (j-mu)!)) cos^{j+mu}(beta/2) (-sin(beta/2))^{j-mu}``,
    mapped to ``m, m'`` by ``d^j_{m m'} = (-1)^{m-m'} d^j_{m' m} = d^j_{-m -m'}``.
    """

    from math import factorial

    sign = 1.0
    if abs(mp) > abs(m):
        sign = (-1.0) ** (m - mp)
        m, mp = mp, m
    if m < 0:
        m, mp = -m, -mp
    j, mu = m, mp
    coefficient = np.sqrt(factorial(2 * j) / (factorial(j + mu) * factorial(j - mu)))
    cos_half = np.sqrt(0.5 * (1.0 + x))
    sin_half = np.sqrt(0.5 * (1.0 - x))
    return sign * coefficient * cos_half ** (j + mu) * (-sin_half) ** (j - mu)


def _wigner_d(m, mp, x, lmax):
    """Return ``d^l_{m m'}(beta)`` for ``l = 0..lmax`` on ``x = cos(beta)`` by upward recursion."""

    x = np.asarray(x, dtype=np.float64)
    out = np.zeros((lmax + 1, len(x)))
    l0 = max(abs(m), abs(mp))
    if l0 > lmax:
        return out
    out[l0] = _wigner_d_start(m, mp, x)
    prev = np.zeros_like(x)
    if l0 == 0:  # the recursion divides by l, so seed it with d^1_00 = cos(beta)
        if lmax == 0:
            return out
        out[1], prev, l0 = x, out[0], 1
    for l in range(l0, lmax):
        num = (2 * l + 1) * (l * (l + 1) * x - m * mp) * out[l] - (l + 1) * np.sqrt(
            (l * l - m * m) * (l * l - mp * mp)
        ) * prev
        den = l * np.sqrt(((l + 1) ** 2 - m * m) * ((l + 1) ** 2 - mp * mp))
        prev = out[l]
        out[l + 1] = num / den
    return out


def lensing_tables(
    lmax: int,
    n_points: int | None = None,
    dtype=jnp.float32,
    beta_max: float | None = np.pi / 8.0,
    taper: float = 0.2,
) -> LensingTables:
    """Tabulate the quadrature and d-functions for :func:`lensed_spectra`.

    ``n_points`` sets the Gauss-Legendre nodes in ``cos(beta)`` over the
    sphere, ``lmax + 1024`` by default. The tables keep those with ``beta <=
    beta_max``, and the weights fall to zero as ``cos^2`` over the last
    ``taper`` of that range. ``beta_max = None`` keeps every node.

    With the default ``pi / 8`` the lensed TT, TE and EE are within 2e-5 of
    the full range up to ``l = 2500`` (``pi / 16``: 5e-5, ``pi / 32``: 2e-4)
    and BB within 1e-3 from ``l = 30``. Below that the taper removes up to 8
    percent of BB, a white spectrum there whose correlation function reaches
    large angles: pass ``beta_max=None`` for it. At ``lmax ~ 3000`` the
    tables take about a second on the host and 100 MB on the device in
    float32, against 700 MB for the full range.
    """

    n = n_points or (lmax + 1024)
    x, w = np.polynomial.legendre.leggauss(n)
    if beta_max is not None:
        beta = np.arccos(x)
        keep = beta <= beta_max
        x, w, beta = x[keep], w[keep], beta[keep]
        start = (1.0 - taper) * beta_max
        ramp = np.clip((beta - start) / max(beta_max - start, 1.0e-300), 0.0, 1.0)
        w = w * np.cos(0.5 * np.pi * ramp) ** 2
    tables = [_wigner_d(m, mp, x, lmax) for m, mp in D_TABLES]
    one_minus_d11 = 1.0 - tables[D_TABLES.index((1, 1))]
    return LensingTables(
        lmax,
        jnp.asarray(x, dtype=jnp.float64),
        jnp.asarray(w, dtype=jnp.float64),
        *(jnp.asarray(table, dtype=dtype) for table in tables),
        jnp.asarray(one_minus_d11, dtype=dtype),
    )
