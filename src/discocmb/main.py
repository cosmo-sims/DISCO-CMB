"""CMB power spectra end to end, for batches of cosmologies.

1. **Sources** (:mod:`discocmb.sources`): one DISCO-EB launch
   (:func:`~discocmb.sources.solve_sources`) integrates every wave mode of
   every cosmology and keeps the source channels at each save time. The
   device then applies the visibility weighting.
2. **Line-of-sight integration** (:mod:`discocmb.transfer`): resample the
   sources onto a shared ``chi`` grid, refine them in ``ln k`` and project
   them against Bessel tables into ``Theta_l(k)`` and ``E_l(k)``.
3. **Power spectra** (:mod:`discocmb.spectra`): TT, TE and EE ``C_l`` and
   ``D_l`` from the transfer functions and the primordial spectrum.
4. **Lensing** (:mod:`discocmb.lensing`): on request, ``C_l^{psi psi}`` from
   the saved Weyl potential. :func:`discocmb.lensing.lensed_spectra` then
   lenses the spectra.

:mod:`discocmb.grids` supplies the grids.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .grids import CMBGrids, cmb_grids
from .lensing import lensing_operators, lensing_potential_transfer
from .sources import as_cosmologies, channels_from_solution, solve_sources
from .spectra import Spectra, spectra_from_transfer
from .transfer import (
    TransferBatch,
    TransferGrids,
    k_band,
    projection_k_chunk,
    projection_operator,
    resample_stencil,
    theta_ell_batch,
)


def compute_transfer_batch(
    cosmologies,
    *,
    grids: CMBGrids | None = None,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int = 1500,
    k_fine_values: np.ndarray | None = None,
    projection_dtype=jnp.float32,
    lensing_potential_ells: np.ndarray | None = None,
    **solve_kwargs,
):
    """Return ``(TransferBatch, TransferGrids)``: everything before ``P_R(k)``.

    :func:`compute_cl_power_spectrum_batch` calls this and then
    :func:`~discocmb.spectra.spectra_from_transfer`. See it for the arguments.
    """

    batch = as_cosmologies(cosmologies)
    if grids is None:
        grids = cmb_grids(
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
    tau, chi_star, channels = channels_from_solution(values)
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

    # One call for the whole batch, chunked over fine wave modes. That reads
    # the Bessel table once and keeps each chunk within the memory budget.
    # Chunking over cosmologies read the table once per group (60 ms for a
    # batch of 128 against 37).
    theta, theta_e = theta_ell_batch(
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
        transfer = TransferBatch(theta, theta_e, None, None, T_cmb)
        tgrids = TransferGrids(ells, k_fine_d, lnk_weights, k_pivot, None, None, None)
        return transfer, tgrids

    # 4. Lensing potential transfer from the saved Weyl potential.
    ells_pp = np.asarray(lensing_potential_ells, dtype=np.int64)
    operator, limber_weights, k_chi = lensing_operators(
        ells_pp, k_sorted, tau_save, tau0_ref, projection_dtype
    )
    theta_psi, limber = lensing_potential_transfer(
        channels[:, 3],
        shift_idx,
        shift_w,
        jnp.asarray(tau0_ref - tau_save),
        chi_star,
        operator,
        limber_weights,
        k_chi,
    )
    transfer = TransferBatch(theta, theta_e, theta_psi, limber, T_cmb)
    tgrids = TransferGrids(
        ells, k_fine_d, lnk_weights, k_pivot, ells_pp, jnp.asarray(k_sorted), k_chi
    )
    return transfer, tgrids


def compute_cl_power_spectrum_batch(
    cosmologies,
    *,
    grids: CMBGrids | None = None,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int = 1500,
    k_fine_values: np.ndarray | None = None,
    projection_dtype=jnp.float32,
    lensing_potential_ells: np.ndarray | None = None,
    **solve_kwargs,
):
    """Return ``(ells, C_l, D_l)`` for a batch, each a :class:`~discocmb.spectra.Spectra` of ``(N, n_ell)``.

    ``C_l`` holds the unlensed ``tt``, ``te`` and ``ee`` spectra in units of
    ``T_cmb^2``, and ``D_l = l(l+1) C_l / 2pi`` the same in ``muK^2``. Pass
    ``lensing_potential_ells`` to get ``C_l^{psi psi}`` at those multipoles as
    a fourth element, ``(N, n_ell_psi)``.
    :func:`discocmb.lensing.lensed_spectra` turns the two into lensed TT, TE,
    EE and BB.

    ``cosmologies`` is a list of DISCO-EB cosmologies of one model,
    ``[discoeb.LCDM(omega_b=..., ...), ...]`` (or ``discoeb.W0WACDM``, ...).

    One modax launch solves every wave mode of every cosmology and returns six
    numbers per save and trajectory, with no history, so only the kernel's own
    memory limits the batch size.

    ``grids`` (from :func:`~discocmb.grids.cmb_grids`) fixes the wave modes,
    multipoles, fine ``k`` grid and save grid. Build it once from a fiducial
    cosmology and every batch reuses the projection operator. Without it the
    batch's first cosmology shapes the grids from the other keyword
    arguments, and the operator gets rebuilt whenever the grids change.

    ``projection_dtype`` sets the precision of the projection's matrix
    products: ``float32`` (default, 2.6e-4 in ``D_l``) or ``float64`` (ten
    times slower on consumer GPUs). ``solve_kwargs`` go to the solver
    (``rtol``, ``atol``, ``first_step``, ``max_steps``).
    """

    batch = as_cosmologies(cosmologies)
    transfer, tgrids = compute_transfer_batch(
        batch,
        grids=grids,
        k_values=k_values,
        ells=ells,
        n_save=n_save,
        n_k_fine=n_k_fine,
        k_fine_values=k_fine_values,
        projection_dtype=projection_dtype,
        lensing_potential_ells=lensing_potential_ells,
        **solve_kwargs,
    )
    # 3. Power spectra (and C_l^{psi psi}) with the primordial spectrum.
    n_s = jnp.asarray([float(c.to_dict()["n_s"]) for c in batch])
    A_s = jnp.asarray([float(c.to_dict()["A_s"]) for c in batch])
    cl, dl, cl_pp = spectra_from_transfer(transfer, tgrids, n_s, A_s)
    if lensing_potential_ells is None:
        return tgrids.ells, cl, dl
    return tgrids.ells, cl, dl, cl_pp


DERIVATIVE_N_K_FINE = 6000
"""Fine wave modes of :func:`cl_power_spectrum_jax`'s ``k`` quadrature.

Four times the 1500 that the spectra themselves need. A derivative in a
parameter that moves the distance to last scattering sees how the fine
grid samples ``j_l(k chi)``: at 1500 the samples alias it, which leaves
``D_l`` within 1e-3 of CLASS but ``dD_l/domega_c`` 27 percent of its
largest value off at ``l = 1200`` and 6 to 12 percent from ``l = 240``. At
6000 it is within 1 percent at every multipole (2026-11-19)."""

DENSITY_INPUTS = ("omega_g", "omega_ur", "omega_c", "omega_b", "omega_de")
THERMAL_INPUTS = ("Y_He", "T_cmb")


def cl_power_spectrum_jax(
    cosmology,
    densities=None,
    thermal=None,
    *,
    grids: CMBGrids | None = None,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int = DERIVATIVE_N_K_FINE,
    k_fine_values: np.ndarray | None = None,
    projection_dtype=jnp.float64,
    **solve_kwargs,
):
    """Return ``(ells, C_l, D_l)`` of one cosmology, differentiable in its inputs.

    ``cosmology`` is one DISCO-EB cosmology, ``discoeb.LCDM(omega_b=..., ...)``.

    ``C_l`` and ``D_l`` are :class:`~discocmb.spectra.Spectra` of shape
    ``(n_ell,)``. ``densities`` (``omega_g, omega_ur, omega_c, omega_b, omega_de``)
    and ``thermal`` (``Y_He, T_cmb``) are columns of DISCO-EB's parameter
    row (:func:`discoeb.solve_inputs`) and default to the cosmology's own.
    Pass them as JAX values to differentiate the spectra with respect to
    them, in forward mode (``jax.jvp``, ``jax.jacfwd``).

    The kernel forms the derivative itself. It carries forward sensitivities
    through the hierarchy and the recombination history, and the source
    algebra sees the densities again, so nothing stores a history. The
    conformal times of the saves are kept quantities too, so the derivative
    carries the conformal age and the distance to every source. The grids
    stay fixed.

    This runs :func:`compute_transfer_batch` and
    :func:`~discocmb.spectra.spectra_from_transfer` on a batch of one. The
    solve uses :func:`~discocmb.sources.polarization_error_weights` unless you
    pass ``error_weights``. The projection defaults to ``float64`` because
    ``float32`` costs 2.6e-4 in ``D_l``, too much for a derivative, and to
    :data:`DERIVATIVE_N_K_FINE` fine wave modes, which the derivatives in
    the densities need. Grids passed as ``grids`` must be that fine too.
    """

    (given,) = as_cosmologies(cosmology, "the cosmology")
    # One cosmology leaves the device idle, so each direction runs in a
    # thread of its own: sooner, and a thread's memory stays that of one
    # sensitivity column. Five columns a thread reserve 9 GB of a 12 GB card.
    solve_kwargs.setdefault("split_derivatives", True)
    inputs = {}
    for names, values in ((DENSITY_INPUTS, densities), (THERMAL_INPUTS, thermal)):
        if values is not None:
            values = jnp.asarray(values, jnp.float64)
            inputs.update({name: values[i] for i, name in enumerate(names)})
    transfer, tgrids = compute_transfer_batch(
        given,
        grids=grids,
        k_values=k_values,
        ells=ells,
        n_save=n_save,
        n_k_fine=n_k_fine,
        k_fine_values=k_fine_values,
        projection_dtype=projection_dtype,
        inputs=inputs or None,
        **solve_kwargs,
    )
    cl, dl, _ = spectra_from_transfer(
        transfer,
        tgrids,
        jnp.asarray([float(given.to_dict()["n_s"])]),
        jnp.asarray([float(given.to_dict()["A_s"])]),
    )
    return tgrids.ells, Spectra(*(c[0] for c in cl)), Spectra(*(d[0] for d in dl))
