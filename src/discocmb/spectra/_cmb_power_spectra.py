"""The unlensed spectra of a batch in one call: :func:`cmb_power_spectra`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .._cosmology import as_cosmologies
from ..grids import Grids
from ..transfer import transfer_functions
from ._unlensed import unlensed_spectra

N_K_FINE = 1500
"""Fine wave modes of the spectra's ``k`` quadrature."""

DERIVATIVE_N_K_FINE = 6000
"""Fine wave modes of the ``k`` quadrature for derivatives of :func:`cmb_power_spectra`.

Four times the 1500 that the spectra themselves need. A derivative in a
parameter that moves the distance to last scattering sees how the fine
grid samples ``j_l(k chi)``: at 1500 the samples alias it, which leaves
``D_l`` within 1e-3 of CLASS but ``dD_l/domega_c`` 27 percent of its
largest value off at ``l = 1200`` and 6 to 12 percent from ``l = 240``. At
6000 it is within 1 percent at every multipole (2026-11-19)."""


def cmb_power_spectra(
    cosmologies,
    *,
    inputs: dict | None = None,
    grids: Grids | None = None,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int | None = None,
    k_fine_values: np.ndarray | None = None,
    projection_dtype=None,
    lensing_potential_ells: np.ndarray | None = None,
    **solve_kwargs,
):
    """Return ``(ells, C_l, D_l)`` for a batch, each a :class:`~discocmb.Spectra` of ``(N, n_ell)``.

    ``C_l`` holds the unlensed ``tt``, ``te`` and ``ee`` spectra in units of
    ``T_cmb^2``, and ``D_l = l(l+1) C_l / 2pi`` the same in ``muK^2``. Pass
    ``lensing_potential_ells`` to get ``C_l^{psi psi}`` at those multipoles as
    a fourth element, ``(N, n_ell_psi)``.
    :func:`~discocmb.lensed_spectra` turns the two into lensed TT, TE, EE
    and BB.

    ``cosmologies`` is one DISCO-EB cosmology or a list of one model's,
    ``[discoeb.LCDM(omega_b=..., ...), ...]`` (or ``discoeb.W0WACDM``, ...).

    One modax launch solves every wave mode of every cosmology and returns six
    numbers per save and trajectory, with no history, so only the kernel's own
    memory limits the batch size.

    ``grids`` (from :meth:`~discocmb.Grids.from_fiducial`) fixes the wave
    modes, multipoles, fine ``k`` grid and save grid. Build it once from a
    fiducial cosmology and every batch reuses the projection operator.
    Without it the batch's first cosmology shapes the grids from the other
    keyword arguments, and every change of grids rebuilds the operator.

    ``projection_dtype`` sets the precision of the projection's matrix
    products: ``float32`` (default, 2.6e-4 in ``D_l``) or ``float64`` (ten
    times slower on consumer GPUs). ``solve_kwargs`` go to the solver
    (``rtol``, ``atol``, ``first_step``, ``max_steps``).

    **Derivatives.** ``inputs``, ``{name: values}`` of columns of DISCO-EB's
    parameter row (:func:`discoeb.solve_inputs`, such as ``omega_c`` or
    ``T_cmb``), replaces the cosmologies' own. Pass them as JAX values to
    differentiate the spectra with respect to them, in forward mode
    (``jax.jvp``, ``jax.jacfwd``). The kernel forms the derivative itself: it
    carries forward sensitivities through the hierarchy and the
    recombination history, and the source algebra sees the inputs again, so
    nothing stores a history. The solve keeps the conformal times of the
    saves too, so the derivative carries the conformal age and the
    distance to every source. The grids stay fixed.

    With ``inputs`` the projection defaults to ``float64``, since
    ``float32`` costs 2.6e-4 in ``D_l``, too much for a derivative, and the
    quadrature to :data:`DERIVATIVE_N_K_FINE` fine modes, which the
    derivatives in the densities need (the ``grids`` you pass must be
    that fine too). Each direction runs in a thread of its own
    (``split_derivatives``): a batch of one leaves the device idle, and a
    thread's memory stays that of one sensitivity column, where five
    columns a thread reserve 9 GB of a 12 GB card.
    """

    batch = as_cosmologies(cosmologies)
    differentiated = inputs is not None
    if n_k_fine is None:
        n_k_fine = DERIVATIVE_N_K_FINE if differentiated else N_K_FINE
    if projection_dtype is None:
        projection_dtype = jnp.float64 if differentiated else jnp.float32
    if differentiated:
        solve_kwargs.setdefault("split_derivatives", True)
        inputs = {name: jnp.asarray(v, jnp.float64) for name, v in inputs.items()}
    transfer, tgrids = transfer_functions(
        batch,
        grids=grids,
        k_values=k_values,
        ells=ells,
        n_save=n_save,
        n_k_fine=n_k_fine,
        k_fine_values=k_fine_values,
        projection_dtype=projection_dtype,
        lensing_potential_ells=lensing_potential_ells,
        inputs=inputs,
        **solve_kwargs,
    )
    # Power spectra (and C_l^{psi psi}) with the primordial spectrum.
    n_s = jnp.asarray([float(c.to_dict()["n_s"]) for c in batch])
    A_s = jnp.asarray([float(c.to_dict()["A_s"]) for c in batch])
    cl, dl, cl_pp = unlensed_spectra(transfer, tgrids, n_s, A_s)
    if lensing_potential_ells is None:
        return tgrids.ells, cl, dl
    return tgrids.ells, cl, dl, cl_pp
