"""Resampling each cosmology's sources from its own conformal times onto the shared ``chi`` grid."""

from __future__ import annotations

import jax
import jax.numpy as jnp

RESAMPLE_STENCIL = 5
"""Points of :func:`resample_stencil`'s Lagrange stencil, centred on the node nearest each target.

Odd, so that the interpolant is smooth where a target sits on a node,
which is every target of the fiducial cosmology. An even stencil changes
sides there: the 4-point one left a kink in the conformal times whose two
slopes differed by 15 percent of ``dD_l/domega_b``, of which ``jax.jvp``
returned one and a central difference the mean (2026-11-19). The 5-point
slope at a node is that mean."""


@jax.jit
def resample_stencil(tau, tau_save, tau0_ref, order=RESAMPLE_STENCIL):
    """Return the stencil ``(i0, w)`` that puts each cosmology's sources on the shared ``chi`` grid.

    ``tau`` is ``(n_c, n_save)``, each cosmology's conformal times at the
    saved scale factors, its last the conformal age ``tau0``. The shared grid
    is ``chi = tau0_ref - tau_save``, which a cosmology reaches at ``tau0 -
    chi``. ``i0`` is ``(n_c, n_save)`` and ``w`` is ``(n_c, n_save, order)``,
    with ``f(tau0 - chi_j) ~ sum_a w[c, j, a] f(tau[c, i0[c, j] + a])``, the
    Lagrange polynomial through ``order`` of the cosmology's own points,
    those about the point nearest the target.
    Targets before its first point clamp to it, where the sources vanish.
    For the fiducial, whose times are ``tau_save``, it is the identity.

    It runs on the device, since the times come out of the solve, and is
    differentiable in them through the weights.
    """

    tau_save = jnp.asarray(tau_save)
    n = tau.shape[1]
    target = tau[:, -1:] - (tau0_ref - tau_save)[None, :]
    target = jnp.clip(target, tau[:, :1], tau[:, -1:])
    fixed = jax.lax.stop_gradient(tau)
    above = jnp.clip(jax.vmap(jnp.searchsorted)(fixed, target), 1, n - 1)
    to_above = jnp.take_along_axis(fixed, above, axis=1) - target
    to_below = target - jnp.take_along_axis(fixed, above - 1, axis=1)
    nearest = jnp.where(to_above <= to_below, above, above - 1)
    i0 = jnp.clip(nearest - order // 2, 0, n - order)
    nodes = jnp.stack(
        [jnp.take_along_axis(tau, i0 + a, axis=1) for a in range(order)], axis=-1
    )
    w = jnp.ones(target.shape + (order,))
    for a in range(order):
        for b in range(order):
            if a != b:
                w = w.at[..., a].multiply(
                    (target - nodes[..., b]) / (nodes[..., a] - nodes[..., b])
                )
    return i0, w


def resample(x, shift_idx, shift_w):
    """Shift ``x``, ``(n_c, ..., n_tau)``, onto the shared ``chi`` grid along its last axis.

    ``shift_idx`` ``(n_c, n_chi)`` and ``shift_w`` ``(n_c, n_chi, order)``
    hold each cosmology's stencil from :func:`resample_stencil`, or a range
    of its ``chi``, and the result is ``(n_c, ..., n_chi)``.

    The weights take the precision of ``x``. In double precision they
    promote the single-precision sources of a solve, and the sum, to double:
    8 ms of a batch of 128 on CLASS's 646 modes, for spectra 1e-5 closer to
    the double sum. Each tap's indices span the shape of the result: with
    the middle axes broadcast, XLA gathered a slice across them for every
    ``(cosmology, chi)``, read along an axis strided by ``n_tau``, five
    times slower.
    """

    lead = (slice(None),) + (None,) * (x.ndim - 2)
    w = shift_w.astype(x.dtype)
    shape = x.shape[:-1] + shift_idx.shape[-1:]
    return sum(
        w[lead + (slice(None), a)]
        * jnp.take_along_axis(
            x,
            jnp.broadcast_to((shift_idx + a)[lead + (slice(None),)], shape),
            axis=-1,
            # resample_stencil keeps every index in range
            mode="promise_in_bounds",
            wrap_negative_indices=False,
        )
        for a in range(shift_w.shape[-1])
    )
