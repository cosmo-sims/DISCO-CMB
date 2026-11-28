"""The projection on a ``chi`` grid stretched per cosmology, for :class:`~discocmb.Pipeline`."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .._numerics import banded
from ..sources import cmb_sources
from ._resample import resample


def stretched_projection(
    channels,
    tau,
    shift_idx,
    shift_w,
    band,
    scale,
    lnk_fine,
    lnk_knots,
    curvature,
    keep,
    bessel,
    bessel_e,
    spans,
):
    """``(Theta_l, E_l)`` at the quadrature modes, ``(n_k_fine, n_ell, n_c)``, on the stretched distance grid.

    :func:`project` puts every cosmology on the fiducial's
    grid in ``chi``, which is dense where the fiducial recombines. A
    cosmology whose distance to last scattering differs by 1 percent, as
    happens along the box at fixed acoustic angle, recombines 140 Mpc off
    that, on the coarse part, and its TT comes out up to 2 percent high at
    ``l = 2500``. The Bessel table depends on ``k chi`` only, so stretching
    the grid per cosmology costs nothing: with ``scale = chi_star /
    chi_star_fiducial``,

        ``Theta_l(k' / scale) = scale int dchi' S(k' / scale, scale chi') j_l(k' chi')``,

    and recombination sits at the fiducial's ``chi'`` in every cosmology.
    ``shift_idx, shift_w`` resample the sources to ``chi = scale chi'``, and
    the spline in ``ln k`` (knots ``lnk_knots``, ``curvature`` the band of
    its second-derivative operator) evaluates them at ``k' / scale``, a
    matrix per cosmology in place of :func:`project`'s shared one. ``bessel`` and
    ``bessel_e`` are tuples of chunks along the quadrature modes. ``keep``, ``(n_k_fine,
    n_chi)``, weights the refined sources (the late-time cut of :class:`~discocmb.Pipeline`).
    ``spans`` gives each chunk's ``(f0, f1, t0, t1, l0, l1)``: its quadrature modes,
    and the saves and multipole nodes its tables hold.
    """

    dtype = bessel[0].dtype
    n_k = lnk_knots.shape[0]
    sources = resample(
        cmb_sources(channels, tau[:, None, :]), shift_idx, shift_w
    ).astype(dtype)  # (c, 3, k, chi)
    target = jnp.clip(
        lnk_fine[None, :] - jnp.log(scale)[:, None], lnk_knots[0], lnk_knots[-1]
    )  # (c, f)
    lower = jnp.clip(
        jax.vmap(lambda t: jnp.searchsorted(lnk_knots, t, side="right"))(target) - 1,
        0,
        n_k - 2,
    )
    h = lnk_knots[lower + 1] - lnk_knots[lower]
    b = (target - lnk_knots[lower]) / h
    a, b, h, curvature = (
        (1.0 - b).astype(dtype),
        b.astype(dtype),
        h.astype(dtype),
        curvature.astype(dtype),
    )
    # The spline in ln k, applied as a spline: the sources' second derivatives at the knots once, then
    # four gathers per quadrature mode. As one matrix per cosmology, (c, f, k), the same interpolation
    # was a dense product over all n_k knots for each of the 2400 modes, and 110 ms of a batch of 128.
    # The second derivatives come from the band of the spline's operator (curvature_band): on CLASS's
    # 646 modes the dense n_k x n_k product took 46 ms, in TF32 and 5e-4 off, the band 8 ms.
    # The knots first and every (cosmology, channel, save) a column, as rows the band and the gathers
    # read in full: a gather along the knots then comes out as (f, c, 3, chi), the layout the product
    # with the tables reads. Left to XLA, the transpose became a layout with the knots innermost, and
    # the longest chunk's gathers, strided by n_k, took 66 ms.
    n_c, _, n_k, n_t = sources.shape
    columns = sources.transpose(2, 0, 1, 3).reshape(n_k, n_c * 3 * n_t)
    sources = columns.reshape(n_k * n_c, 3, n_t)
    second = banded(curvature, columns).reshape(n_k * n_c, 3, n_t)
    thetas, thetas_e = [], []
    n_ell = band.shape[0]
    a, b, h, lower = a.T, b.T, h.T, lower.T  # (f, c)
    # the row of each (quadrature mode, cosmology)'s lower knot: knot-major, as ``sources``
    first = lower * n_c + jnp.arange(n_c)[None, :]  # (f, c)
    for table, table_e, (f0, f1, t0, t1, l0, l1) in zip(bessel, bessel_e, spans):
        part = slice(f0, f1)
        lo = first[part]
        a_, b_, h_ = (
            a[part, :, None, None],
            b[part, :, None, None],
            h[part, :, None, None],
        )
        refined = (
            a_ * sources[lo, :, t0:t1]
            + b_ * sources[lo + n_c, :, t0:t1]
            + ((a_**3 - a_) * h_**2 / 6.0) * second[lo, :, t0:t1]
            + ((b_**3 - b_) * h_**2 / 6.0) * second[lo + n_c, :, t0:t1]
        ) * keep[part, None, None, t0:t1]  # (f, c, 3, chi)
        # the nodes outside l0:l1 have none of these modes in their band: weighted_spectra masks them out
        outside = ((0, 0), (l0, n_ell - l1), (0, 0))
        n_f, n_c, _, n_t = refined.shape
        flat, flat_table = (
            refined.reshape(n_f, n_c, 3 * n_t),
            table.reshape(n_f, l1 - l0, 3 * n_t),
        )
        thetas.append(jnp.pad(jnp.einsum("fcx,flx->flc", flat, flat_table), outside))
        thetas_e.append(
            jnp.pad(jnp.einsum("fct,flt->flc", refined[:, :, 2], table_e), outside)
        )
    # (f, l, c), single precision and without the factor ``scale``: weighted_spectra integrates them as they are
    return jnp.concatenate(thetas), jnp.concatenate(thetas_e)
