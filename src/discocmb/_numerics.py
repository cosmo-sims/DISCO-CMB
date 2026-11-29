"""Numerics shared by the stages: a cached builder, trapezoid weights and a cubic spline.

:class:`Spline` is a natural cubic spline batched over the columns of ``y``,
moved from DISCO-EB, which no longer uses it. :func:`curvature_band` gives
its second-derivative operator as a band, and :func:`every_ell` splines
sampled spectra onto every multipole.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

CACHE_SIZE = 2
"""Number of argument sets whose results an :func:`array_cache` keeps."""


def array_cache(function):
    """Wrap ``function`` in a :func:`functools.lru_cache` of :data:`CACHE_SIZE` that accepts NumPy arrays.

    The key uses each array's dtype, shape and contents, and ``function``
    receives read-only copies. Other arguments must be hashable. The
    wrapper's ``cache_clear`` empties the cache.
    """

    def key(value):
        if isinstance(value, np.ndarray):
            return (np.ndarray, value.dtype.str, value.shape, value.tobytes())
        return value

    def unkey(value):
        if isinstance(value, tuple) and len(value) == 4 and value[0] is np.ndarray:
            _, dtype, shape, data = value
            return np.frombuffer(data, dtype=dtype).reshape(shape)
        return value

    @functools.lru_cache(maxsize=CACHE_SIZE)
    def cached(*keys):
        return function(*(unkey(k) for k in keys))

    @functools.wraps(function)
    def wrapper(*args):
        return cached(*(key(a) for a in args))

    wrapper.cache_clear = cached.cache_clear  # ty: ignore[missing-attribute]
    return wrapper


def trapezoid_weights(x, xp=np):
    """Return trapezoid weights ``w`` on ``x``, so that ``int f ~ sum_j w_j f(x_j)``.

    ``xp`` is ``np`` on the host or ``jnp`` under ``jit``. The weights stay
    positive whichever way ``x`` runs.
    """

    half = 0.5 * xp.abs(xp.diff(x))
    return xp.pad(half, (0, 1)) + xp.pad(half, (1, 0))


@register_pytree_node_class
class Spline:
    def __init__(
        self,
        xin: jnp.ndarray,
        yin: jnp.ndarray,
    ):
        """
        Build a natural cubic spline through the points (x, y).

        Solves the tridiagonal system for the second derivatives with the
        Thomas algorithm, with natural boundary conditions (S[0] = S[-1] = 0).

        Args:
            x: 2D array of x-coordinates, sorted in increasing order.
            y: 2D array of y-coordinates (first axis as x, second the batch).
        """
        # Promote 1d xin or yin to 2d with a batch axis
        xin = xin.reshape(xin.shape[0], -1)
        yin = yin.reshape(yin.shape[0], -1)

        # Forward-fill trailing NaNs. Filled x grows by 1 percent per point to
        # stay increasing.
        def _fill_forward(last_observed_yi, yi, fac):
            yi = jnp.where(jnp.isnan(yi), last_observed_yi * fac, yi)
            return yi, yi

        n = yin.shape[0]
        _, y = jax.lax.scan(lambda c, v: _fill_forward(c, v, 1.0), yin[0], yin)
        _, x = jax.lax.scan(lambda c, v: _fill_forward(c, v, 1.01), xin[0], xin)

        if n < 2:
            raise ValueError("There must be at least two data points.")

        # Knot spacings
        h = x[1:] - x[:-1]  # shape: (n-1,)

        # Second derivatives S at the knots, by the Thomas algorithm
        m = n - 2  # number of interior points
        y = y + jnp.zeros((1, x.shape[1]))  # broadcast y to x's batch axis
        B = y.shape[1]
        Bx = x.shape[1]
        if m > 0:
            # Tridiagonal system for S[1] ... S[n-2]
            a = h[:-1]  # lower diagonal (length m)
            b_diag = 2 * (h[:-1] + h[1:])  # main diagonal (length m)
            c = h[1:]  # upper diagonal (length m)
            d = 6 * ((y[2:] - y[1:-1]) / h[1:] - (y[1:-1] - y[:-2]) / h[:-1])

            # Forward elimination
            cp = jnp.zeros((m, Bx))
            cp = cp.at[0].set(c[0] / b_diag[0])

            def forward_step_cp(i, cp):
                denom = b_diag[i] - a[i] * cp[i - 1]
                return cp.at[i].set(c[i] / denom)

            cp = jax.lax.fori_loop(1, m - 1, forward_step_cp, cp)

            dp = jnp.zeros((m, B))
            dp = dp.at[0].set(d[0] / b_diag[0])

            def forward_step_dp(i, dp):
                denom = b_diag[i] - a[i] * cp[i - 1]
                return dp.at[i].set((d[i] - a[i] * dp[i - 1]) / denom)

            dp = jax.lax.fori_loop(1, m, forward_step_dp, dp)

            # Backward substitution
            S_interior = jnp.zeros((m, B))
            S_interior = S_interior.at[m - 1].set(dp[m - 1])

            def backward_step(i, S_int):
                idx = m - 2 - i
                S_int = S_int.at[idx].set(dp[idx] - cp[idx] * S_int[idx + 1])
                return S_int

            S_interior = jax.lax.fori_loop(0, m - 1, backward_step, S_interior)

            zeros = jnp.zeros((1, B))
            # Natural boundary conditions: S[0] = S[-1] = 0.
            S_full = jnp.concatenate([zeros, S_interior, zeros], axis=0)
        else:
            # Two points: linear interpolation
            S_full = jnp.zeros((2, B))

        self._n_ = n
        self._x_, self._y_, self._S_full_ = x, y, S_full

    # pytree flattening
    def tree_flatten(self):
        return (self._x_, self._y_, self._S_full_), {"n": self._n_}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)  # skip __init__
        obj._x_, obj._y_, obj._S_full_ = children
        obj._n_ = aux_data["n"]
        return obj

    def _find_index(self, x_new):
        """Return the interval index ``i`` with ``x[i] <= x_new < x[i+1]``, clipped to the grid."""
        x_new_ = jnp.atleast_2d(x_new)
        return jnp.clip(
            jnp.sum(self._x_[:, None, :] < x_new_[None, :, :], axis=0) - 1,
            0,
            self._n_ - 2,
        )

    def evaluate(self, x_new: jnp.ndarray):
        """
        Evaluate the spline at new x positions.

        Args:
            x_new: scalar or 1D array of x values.

        Returns:
            The interpolated y values.
        """
        x_new = jnp.atleast_1d(x_new)
        x_new = x_new.reshape(x_new.shape[0], -1)  # add a batch axis if missing
        idx = self._find_index(x_new)
        xidx = jnp.take_along_axis(self._x_, idx, axis=0)
        xidxp1 = jnp.take_along_axis(self._x_, idx + 1, axis=0)
        yidx = jnp.take_along_axis(self._y_, idx, axis=0)
        yidxp1 = jnp.take_along_axis(self._y_, idx + 1, axis=0)
        Sidx = jnp.take_along_axis(self._S_full_, idx, axis=0)
        Sidxp1 = jnp.take_along_axis(self._S_full_, idx + 1, axis=0)

        h_local = xidxp1 - xidx
        d_val = x_new - xidx  # local offset
        t = d_val / h_local  # normalized coordinate
        A = 1 - t
        B = t
        # Cubic from the end values and second derivatives
        y_new = (
            A * yidx
            + B * yidxp1
            + ((A**3 - A) * Sidx + (B**3 - B) * Sidxp1) * (h_local**2) / 6.0
        )
        return y_new


def curvature_band(knots, tolerance: float = 1.0e-7) -> np.ndarray:
    """Return the natural cubic spline's second derivatives at ``knots`` as a band ``(2b + 1, n)``.

    Row ``d`` holds ``C[j, j + d - b]``, where ``C`` maps a series at the
    knots to its spline's second derivatives there. ``C`` is dense, but its
    entries fall off geometrically away from the diagonal, so the band ``b``
    past which no row drops more than ``tolerance`` of its largest entry
    reproduces it to single precision, at ``2b + 1`` products an entry in
    place of ``n``. :func:`banded` applies it.
    """

    n = len(knots)
    full = np.asarray(Spline(jnp.asarray(knots), jnp.eye(n))._S_full_)
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    largest = np.maximum(np.abs(full).max(axis=1), np.finfo(np.float64).tiny)
    b = next(
        b
        for b in range(n)
        if np.all(
            np.where(distance > b, np.abs(full), 0.0).sum(axis=1) <= tolerance * largest
        )
    )
    band = np.zeros((2 * b + 1, n))
    for d in range(-b, b + 1):
        rows = np.arange(max(0, -d), min(n, n - d))
        band[d + b, rows] = full[rows, rows + d]
    return band


def banded(band, y):
    """Return ``C y`` along the first axis of ``y``, for ``C`` given by its band (:func:`curvature_band`)."""

    b, n = (band.shape[0] - 1) // 2, y.shape[0]
    pad = jnp.pad(y, ((b, b),) + ((0, 0),) * (y.ndim - 1))
    column = (n,) + (1,) * (y.ndim - 1)
    out = band[0].reshape(column) * pad[:n]
    for d in range(1, 2 * b + 1):
        out = out + band[d].reshape(column) * pad[d : d + n]
    return out


def every_ell(ells, cl, lmax: int, power: int = 1):
    """Return ``C_l`` at every ``l = 0..lmax``, ``(n_c, lmax + 1)``, from samples ``(n_c, n_ell)`` at sorted ``ells``.

    The projection computes a few dozen multipoles and the lensing sums need
    every one. This fits a natural cubic spline in ``ln l`` to ``[l(l+1)]^power
    C_l``, which is nearly flat for ``power = 1`` (CMB spectra) and ``power =
    2`` (lensing potential). The result is zero below ``ells[0]``, and
    ``ells[-1]`` must reach ``lmax``. Gaps where the spectrum curves sharply
    cost accuracy. Sampling TT at ``l = 2, 4`` misses ``l = 3`` by 5e-3, so
    sample every multipole there. The spline passes through the samples, so
    the values at ``ells`` are the samples themselves.
    """

    ells = np.asarray(ells, dtype=np.float64)
    if ells[-1] < lmax:
        raise ValueError(f"samples end at l = {ells[-1]:.0f}, below lmax = {lmax}")
    ell = np.arange(lmax + 1, dtype=np.float64)
    inside = ell >= ells[0]
    weight = (ells * (ells + 1.0)) ** power
    spline = Spline(
        jnp.log(jnp.asarray(ells)), (jnp.asarray(cl, dtype=jnp.float64) * weight).T
    )
    values = spline.evaluate(
        jnp.log(jnp.asarray(np.where(inside, ell, ells[0])))
    )  # (lmax + 1, n_c)
    unweight = np.where(inside, ell * (ell + 1.0), 1.0) ** power
    return jnp.where(inside[None, :], (values / unweight[:, None]).T, 0.0)
