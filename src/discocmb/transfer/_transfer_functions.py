"""The transfer functions of a batch from the sources its solve kept: :func:`transfer_functions`."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..sources._channels import weighted_channels
from ..sources._component import LineOfSightSources
from ._lensing_potential import lensing_transfer
from ._projection import project
from ._resample import resample_stencil


class Transfers(NamedTuple):
    """The transfer functions of a batch, from :func:`transfer_functions`.

    The spectra are quadratic forms of these, weighted by the primordial
    spectrum (:func:`~discocmb.cmb_power_spectrum`), so a change of ``A_s``
    or ``n_s`` alone needs no new solve. A JAX pytree, like the
    :class:`~discocmb.Grid` it carries.
    """

    #: The temperature transfer functions ``(n_k_fine, n_ell, n_c)`` at
    #: ``k_fine / scale``, without the factor ``scale``.
    theta: jax.Array
    #: The E-mode transfer functions, likewise.
    theta_e: jax.Array
    #: Each distance to last scattering over the fiducial's, ``(n_c,)``.
    scale: jax.Array
    #: The lensing potential's transfer functions at its exact multipoles,
    #: ``(n_c, n_ell_exact, n_k_lensing)``.
    theta_psi: jax.Array
    #: The Limber integrand of the lensing potential without ``P_R``,
    #: ``(n_c, n_ell_limber, n_save)``.
    limber: jax.Array
    #: The :class:`~discocmb.Grid` the sources were projected on.
    grid: Any


def _extrapolated(weyl, k_values, k_lensing):
    """Return the Weyl potential ``(n_c, n_k, n_save)`` continued to the modes ``k_lensing`` past the solved ``k_values``.

    Only the Limber integral reads it there, at ``z < 1``, where ``k^2 phi =
    A + B ln k`` continues the last two solved modes: the form of the
    matter transfer function well inside the horizon at equality.
    """

    if len(k_lensing) == len(k_values):
        return weyl
    k_last, k_before = k_values[-1], k_values[-2]
    last, before = k_last**2 * weyl[:, -1], k_before**2 * weyl[:, -2]  # (n, n_save)
    slope = (last - before) / np.log(k_last / k_before)
    k_more = jnp.asarray(k_lensing[len(k_values) :])[None, :, None]
    more = (last[:, None] + slope[:, None] * jnp.log(k_more / k_last)) / k_more**2
    return jnp.concatenate([weyl, more], axis=1)


def _projected(channels, tau, idx, w, scale, grid, chunk):
    """Return :func:`project`'s ``(Theta_l, E_l)`` of every cosmology, ``chunk`` of them at a time.

    A compiled program need not run the chunks of :func:`project` along the
    quadrature modes in turn, and holds their temporaries, arrays of
    ``(n_k_fine, 3, n_chi)`` per cosmology, together. A forward-mode
    derivative multiplies them by its tangents: for a second derivative of
    16 cosmologies in seven parameters, 14 tangents each, the compiled
    program's temporaries take 3.7 GiB, and 2.0 in chunks of four.
    :func:`jax.lax.map` is a loop, whose body holds one group's.
    """

    layout, ops = grid.layout, grid.operators
    lnk_fine = jnp.log(jnp.asarray(layout.k_fine))

    def group(channels, tau, idx, w, scale):
        return project(
            channels,
            tau,
            idx,
            w,
            ops.band,
            scale,
            lnk_fine,
            ops.lnk_knots,
            ops.lnk_curvature,
            ops.keep,
            ops.bessel,
            ops.bessel_e,
            layout.spans,
        )

    arguments = (channels, tau, idx, w, scale)
    n_c = scale.shape[0]
    if chunk is None or chunk >= n_c:
        return group(*arguments)
    pad = (-n_c) % chunk  # of the last cosmology: zeros would have ``scale = 0``
    groups = tuple(
        jnp.concatenate([x, jnp.broadcast_to(x[-1:], (pad, *x.shape[1:]))]).reshape(
            -1, chunk, *x.shape[1:]
        )
        for x in arguments
    )
    theta, theta_e = jax.lax.map(lambda one: group(*one), groups)

    def joined(x):  # (n_groups, f, l, chunk) to (f, l, n_c)
        return jnp.moveaxis(x, 0, 2).reshape(*x.shape[1:3], -1)[..., :n_c]

    return joined(theta), joined(theta_e)


def transfer_functions(values, grid, *, chunk: int | None = None) -> Transfers:
    """Return the :class:`Transfers` of the sources ``values`` that a solve kept on ``grid``.

    ``values`` is :func:`discoeb.solve_eb`'s ``(n_c, 7, n_k, n_save)`` of
    :attr:`~discocmb.LineOfSightSources.keep` at the modes ``grid.k_values`` and the
    scale factors ``grid.a_save``. Traceable, and differentiable in
    ``values``.

    Each cosmology reaches conformal times of its own at the saves, its
    last the conformal age. A 5-point stencil resamples its sources onto the
    fiducial's distances, stretched by its distance to last scattering over
    the fiducial's (:func:`project`), and the Bessel tables of ``grid``
    project them onto the multipoles. The lensing potential's transfer
    reads the Weyl potential on the unstretched grid, since its kernel is
    broad in ``chi``.

    ``chunk`` projects that many cosmologies at a time, in a loop of one
    compiled program, and bounds the memory of the projection by the chunk
    in place of the batch. The transfer functions are those of each group
    projected as a batch of its own. Set it for a forward-mode derivative of
    a batch, which projects every tangent of every cosmology, and
    :func:`~discocmb.lensed_spectra`'s ``chunk`` with it: for a second
    derivative of 16 cosmologies in seven parameters lensing 16 at a time
    takes 11.7 GiB, lensing four at a time 3.7 GiB, all of it the
    projection's, and both in fours 2.0 GiB.
    """

    layout, ops = grid.layout, grid.operators
    tau_save = jnp.asarray(layout.tau_save)
    tau_end = float(layout.tau_save[-1])
    channels = weighted_channels(values)  # (n_c, 5, n_k, n_save)
    tau = values[:, LineOfSightSources.keep.index("tau"), 0]  # (n_c, n_save)
    # Each distance to the scale factor of the fiducial's visibility peak.
    # Recombination lies within a part in a thousand of that scale factor in
    # every cosmology, and unlike the peak of the saved visibility this
    # distance is smooth in the parameters.
    chi_star = tau[:, -1] - tau[:, layout.i_star]
    scale = chi_star / layout.chi_star
    idx, w = resample_stencil(tau / scale[:, None], tau_save, tau_end)
    theta, theta_e = _projected(channels, tau, idx, w, scale, grid, chunk)
    shift_idx, shift_w = resample_stencil(tau, tau_save, tau_end)
    weyl = _extrapolated(channels[:, 3], layout.k_values, layout.k_lensing)
    theta_psi, limber = lensing_transfer(
        weyl,
        shift_idx,
        shift_w,
        tau_end - tau_save,
        chi_star,
        ops.lensing_exact,
        ops.limber_weights,
        ops.k_chi,
    )
    return Transfers(theta, theta_e, scale, theta_psi, limber, grid)
