"""The transfer functions of a batch: solve, resample and project, with the lensing potential on request."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .._cosmology import as_cosmologies
from ..grids import Grids
from ..sources import solve_sources, source_channels
from ._lensing_potential import lensing_operators, lensing_transfer
from ._projection import k_band, project, projection_k_chunk, projection_operator
from ._resample import resample_stencil


class Transfers(NamedTuple):
    """Cosmology-dependent transfer tables of a batch, from :func:`~discocmb.transfer_functions`.

    The spectra are quadratic forms of these tables weighted by ``P_R(k)``
    (:func:`~discocmb.spectra.unlensed_spectra`), so changing only
    ``A_s`` or ``n_s`` needs no new solve.
    """

    theta: jax.Array  # (n_c, n_ell, n_k_fine) temperature transfer Theta_l(k), float64, zero outside each l's k band
    theta_e: jax.Array  # (n_c, n_ell, n_k_fine) E-mode transfer
    theta_psi: (
        jax.Array | None
    )  # (n_c, n_ell_psi_exact, n_k) lensing-potential transfer at the solved modes
    limber: (
        jax.Array | None
    )  # (n_c, n_ell_psi_limber, n_chi) the Limber integrand without P_R
    T_cmb: jax.Array  # (n_c,)


class TransferGrids(NamedTuple):
    """Cosmology-independent arrays that :func:`~discocmb.spectra.unlensed_spectra` contracts a :class:`Transfers` with."""

    ells: np.ndarray
    k_fine: jax.Array
    lnk_weights: jax.Array
    k_pivot: float
    ells_psi: np.ndarray | None  # the lensing-potential multipoles, exact ones first
    k_values: jax.Array | None  # the solved modes, ascending
    k_limber: jax.Array | None  # (n_ell_limber, n_chi) k_chi of the Limber multipoles


def transfer_functions(
    cosmologies,
    *,
    grids: Grids | None = None,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int = 1500,
    k_fine_values: np.ndarray | None = None,
    projection_dtype=jnp.float32,
    lensing_potential_ells: np.ndarray | None = None,
    **solve_kwargs,
):
    """Return ``(Transfers, TransferGrids)``: everything before ``P_R(k)``.

    :func:`~discocmb.cmb_power_spectra` calls this and then
    :func:`~discocmb.spectra.unlensed_spectra`. See it for the arguments.
    """

    batch = as_cosmologies(cosmologies)
    if grids is None:
        grids = Grids.from_fiducial(
            batch[0],
            k_values=k_values,
            ells=ells,
            n_save=n_save,
            n_k_fine=n_k_fine,
            k_fine_values=k_fine_values,
        )
    k_values, ells, k_fine, tau_save, a_save = grids
    tau0_ref = grids.tau_end

    # 1. Sources: one DISCO-EB launch keeps the source channels at every save.
    # The kept names join the kernel-cache key, so like the right-hand side
    # they compile once per model and no batch uploads anything extra.
    k_sorted = np.sort(np.asarray(k_values, dtype=np.float64))
    values = solve_sources(batch, k_sorted, a_save, **solve_kwargs)
    # (n_cosmo, 7, n_k, n_save), then the visibility weighting. The solve
    # integrates in the scale factor: each cosmology's conformal times at
    # the saves, and with them its conformal age, come out of it.
    tau, chi_star, channels = source_channels(values)
    del values

    # 2. Line-of-sight integration onto the shared chi grid.
    interp, bessel, bessel_e, lnk_weights = projection_operator(
        ells, k_sorted, k_fine, tau_save, tau0_ref, projection_dtype
    )
    ells_d = jnp.asarray(ells, dtype=jnp.float64)
    k_fine_d = jnp.asarray(k_fine)
    # The per-cosmology arrays (resampling stencils, k bands) are batched
    # device programs: an eager per-cosmology ``jnp`` loop here cost 80 ms of
    # host time a batch and stalled on the running kernel.
    chi_max = float(tau0_ref - tau_save[0])
    shift_idx, shift_w = resample_stencil(tau, jnp.asarray(tau_save), tau0_ref)
    bands = k_band(ells_d, k_fine_d, chi_max, chi_star)
    # by key: the base Model type declares no parameters of its own
    T_cmb = jnp.stack(
        [jnp.asarray(c.to_dict()["T_cmb"], dtype=jnp.float64) for c in batch]
    )
    k_pivot = float(batch[0].to_dict()["k_p"])

    # One call for every cosmology of the batch, chunked over fine wave modes. That reads
    # the Bessel table once and keeps each chunk within the memory budget.
    # Chunking over cosmologies read the table once per group (60 ms for a
    # batch of 128 against 37).
    theta, theta_e = project(
        channels,
        tau,
        shift_idx,
        shift_w,
        bands,
        interp,
        bessel,
        bessel_e,
        k_chunk=projection_k_chunk(
            len(batch), len(k_fine), len(tau_save), projection_dtype
        ),
    )
    if lensing_potential_ells is None:
        transfer = Transfers(theta, theta_e, None, None, T_cmb)
        tgrids = TransferGrids(ells, k_fine_d, lnk_weights, k_pivot, None, None, None)
        return transfer, tgrids

    # 4. Lensing potential transfer from the saved Weyl potential.
    ells_pp = np.asarray(lensing_potential_ells, dtype=np.int64)
    operator, limber_weights, k_chi = lensing_operators(
        ells_pp, k_sorted, tau_save, tau0_ref, projection_dtype
    )
    theta_psi, limber = lensing_transfer(
        channels[:, 3],
        shift_idx,
        shift_w,
        jnp.asarray(tau0_ref - tau_save),
        chi_star,
        operator,
        limber_weights,
        k_chi,
    )
    transfer = Transfers(theta, theta_e, theta_psi, limber, T_cmb)
    tgrids = TransferGrids(
        ells, k_fine_d, lnk_weights, k_pivot, ells_pp, jnp.asarray(k_sorted), k_chi
    )
    return transfer, tgrids
