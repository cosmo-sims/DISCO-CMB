"""The wave-number, time and multipole grids, and the modes of a solve and of its quadrature."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from discoeb import A_START

from .._cosmology import fiducial
from ._summary import _grid_summary, _kernel_thermal_history

DEFAULT_CMB_ELLS = np.unique(
    np.concatenate(
        [np.arange(2, 40, 2), np.arange(40, 200, 5), np.arange(200, 2501, 50)]
    )
).astype(np.int64)
"""Default multipoles for ``C_l``."""


def _resample_from_density(x, density, n):
    """Return ``n`` points drawn from ``x`` in proportion to ``density``."""

    cdf = np.cumsum(density) * (x[1] - x[0])
    cdf -= cdf[0]
    cdf /= cdf[-1]
    return np.interp(np.linspace(0.0, 1.0, n), cdf, x)


def k_grid(
    cosmology,
    *,
    n: int = 200,
    mode: str = "ode",
    k_min: float = 1.0e-5,
    k_max: float = 0.5,
    ell_min: int = 2,
    ell_max: int = 2500,
    n_ell_samples: int = 30,
    n_eval: int = 5000,
) -> np.ndarray:
    """Return a nonuniform wavenumber grid, densest where the sources vary.

    ``mode="ode"`` resolves the sources' acoustic oscillations (period from
    ``r_s``, envelope from ``k_D``). The perturbation solve runs on it.
    ``mode="cl"`` also weights each ``k`` by how many multipoles project onto
    it, ``k ~ l / chi_star``. The ``C_l`` quadrature uses this finer grid.
    ``cosmology`` is one DISCO-EB cosmology, ``discoeb.LCDM(omega_b=..., ...)``,
    whose thermal history shapes the grid.
    """

    cosmology, model = fiducial(cosmology)
    summary = _grid_summary(cosmology, model)
    x = np.linspace(np.log(k_min), np.log(k_max), n_eval)
    k = np.exp(x)
    primordial = k ** (dict(cosmology)["n_s"] + 2.0)
    acoustic_curv = (1.0 / summary["r_s"]) ** 2
    damped = primordial * np.exp(-((k / summary["k_D"]) ** 2))

    if mode == "cl":
        sigma_k = 1.0 / summary["delta_tau_rec"]
        chi_star = summary["tau0"] - summary["tau_star"]
        ell_samples = np.unique(
            np.geomspace(ell_min, ell_max, n_ell_samples).astype(int)
        )
        raw_weight = np.zeros_like(k)
        for ell in ell_samples:
            envelope = np.exp(-0.5 * ((k - ell / chi_star) / (3.0 * sigma_k)) ** 2)
            raw_weight += np.maximum(acoustic_curv, sigma_k**2) * envelope * damped
        floor = 1.0e-6 * np.max(raw_weight)
    else:
        smooth_curv = (k * summary["r_s"]) ** 2 / summary["tau_eq"] ** 2
        raw_weight = np.maximum(acoustic_curv, smooth_curv) * damped
        floor = 0.005 * np.max(raw_weight)

    grid = np.exp(_resample_from_density(x, (raw_weight + floor) ** (1.0 / 3.0), n))
    grid[0], grid[-1] = k_min, k_max
    return grid


def tau_grid(
    cosmology,
    k_values,
    n: int,
    *,
    n_eval: int = 10000,
) -> np.ndarray:
    """Return a nonuniform conformal-time grid for saving the sources.

    The sources peak sharply at recombination (width ``delta_tau_rec``), vary
    on the sound-horizon scale and may bump at reionization. The sampling
    density is the cube root of the sum of those three weights. The grid
    runs from this cosmology's conformal time at ``A_START``, where the solve
    starts, to its conformal age. ``cosmology`` is one DISCO-EB cosmology
    (``discoeb.LCDM(omega_b=..., ...)``).
    """

    k_arr = np.asarray(k_values, dtype=np.float64)
    s = _grid_summary(*fiducial(cosmology))
    tau0 = s["tau0"]

    tau = np.linspace(s["tau_start"], tau0, n_eval, dtype=np.float64)
    weight = (
        np.exp(-0.5 * ((tau - s["tau_star"]) / s["delta_tau_rec"]) ** 2)
        / s["delta_tau_rec"] ** 2
    )
    weight += (
        np.exp(-0.5 * ((tau - s["tau_star"]) / s["r_s"]) ** 2)
        * (float(k_arr[-1]) / np.sqrt(3.0)) ** 2
    )
    weight += (
        0.3
        * np.exp(-0.5 * ((tau - s["tau_reion"]) / s["delta_tau_reion"]) ** 2)
        / s["delta_tau_reion"] ** 2
    )

    tau_save = _resample_from_density(
        tau, (weight + 0.005 * np.max(weight)) ** (1.0 / 3.0), n
    )
    tau_save[0], tau_save[-1] = s["tau_start"], tau0
    return tau_save


def scale_factors(cosmology, tau) -> np.ndarray:
    """Return the scale factors at which ``cosmology`` has the conformal times ``tau``.

    From the conformal time the grid summary's trajectory kept, by a cubic
    spline of ``ln a`` in ``ln tau``. The ends are ``A_START`` and 1 exactly.
    """

    from scipy.interpolate import CubicSpline

    tau_grid, a_grid, _ = _kernel_thermal_history(*fiducial(cosmology))
    tau = np.asarray(tau, dtype=np.float64)
    a = np.exp(CubicSpline(np.log(tau_grid), np.log(a_grid))(np.log(tau)))
    a = np.clip(a, A_START, 1.0)
    if tau[0] <= tau_grid[0]:
        a[0] = A_START
    if tau[-1] >= tau_grid[-1]:
        a[-1] = 1.0
    return a


class Grids(NamedTuple):
    """Grids of one CMB computation, shaped by a fiducial cosmology.

    ``k_values`` holds the solved wave modes, ``k_fine`` the quadrature grid
    the projection refines the sources onto, ``ells`` the multipoles, ``tau_save`` the
    fiducial's conformal times of the saves and ``a_save`` its scale factors
    there, which the solve saves at. :meth:`from_fiducial` builds them. Passing
    them to :func:`~discocmb.cmb_power_spectra` keeps one
    projection operator across batches.
    """

    k_values: np.ndarray
    ells: np.ndarray
    k_fine: np.ndarray
    tau_save: np.ndarray
    a_save: np.ndarray

    @property
    def tau_end(self) -> float:
        """The fiducial's conformal age, where the shared ``chi`` grid starts."""
        return float(self.tau_save[-1])

    @classmethod
    def from_fiducial(
        cls,
        cosmology,
        *,
        k_values: np.ndarray | None = None,
        ells: np.ndarray | None = None,
        n_save: int = 1000,
        n_k_fine: int = 1500,
        k_fine_values: np.ndarray | None = None,
    ) -> Grids:
        """Return :class:`Grids` shaped by ``cosmology``, to reuse across batches.

        ``cosmology`` is one fiducial DISCO-EB cosmology,
        ``discoeb.LCDM(omega_b=..., ...)`` or ``cosmologies[0]``.

        Nearby cosmologies share where their sources vary, so one fiducial's grids
        serve them all. Fixed grids let
        :func:`~discocmb.transfer.projection_operator` build the Bessel table and
        ``ln k`` refinement matrix once instead of spending 0.3 s per batch.

        The solve saves every cosmology at the same scale factors, from its
        start to today, so none needs a margin: the projection resamples its
        sources from its own conformal times onto the fiducial's ``chi`` grid. The
        further its conformal age lies from the fiducial's, the less of the
        grid's resolution sits on its recombination (2.7e-4 in ``D_l`` at 1
        percent, 1.0e-3 at 2 percent and 4.4e-3 at 5 percent, measured with the
        constant shift this resampling generalises).
        """

        one = cosmology
        if k_values is None:
            k_values = k_grid(one, n=128, mode="ode")
        if ells is None:
            ells = DEFAULT_CMB_ELLS
        k_values = np.asarray(k_values, dtype=np.float64)
        ells = np.asarray(ells, dtype=np.int64)
        tau_save = tau_grid(one, k_values, n_save)
        a_save = scale_factors(one, tau_save)
        if k_fine_values is None:
            k_fine = k_grid(
                one,
                n=n_k_fine,
                mode="cl",
                k_min=float(k_values[0]),
                k_max=float(k_values[-1]),
                ell_max=int(np.max(ells)),
            )
        else:
            k_fine = np.asarray(k_fine_values, dtype=np.float64)
        return cls(k_values, ells, k_fine, tau_save, a_save)


K_LOW = 0.01
"""Wave number (Mpc^-1) below which :func:`solve_modes` spaces the solved modes uniformly."""

LOW_STEP = 2.0e-4
"""Spacing (Mpc^-1) of the solved modes below :data:`K_LOW`.

The polarization source at reionization oscillates in ``k`` with period
``2 pi / (tau_reio - tau_rec)``, about 1.5e-3 / Mpc, which the logarithmic
modes of :func:`k_grid` sample once there: EE at ``l < 30`` came out 1.5
percent off."""


def solve_modes(k_own) -> np.ndarray:
    """Return the modes ``k_own`` with uniform steps of :data:`LOW_STEP` up to :data:`K_LOW` where they are wider apart."""

    k_own = np.asarray(k_own, dtype=np.float64)
    wide = np.flatnonzero((np.diff(k_own) > LOW_STEP) & (k_own[:-1] < K_LOW))
    if not len(wide):
        return k_own
    start = k_own[wide[0]]
    return np.concatenate(
        [k_own[k_own < start], np.arange(start, K_LOW, LOW_STEP), k_own[k_own >= K_LOW]]
    )


def quadrature_modes(
    k_min: float, k_max: float, step: float, k_turn: float = 0.01
) -> np.ndarray:
    """Return wave modes for the ``C_l`` quadrature, uniform in ``u = (k + k_turn ln k) / step``.

    ``Theta_l(k)^2`` oscillates in ``k`` with period ``pi / chi_star``, about
    2.3e-4 / Mpc, at every multipole. A trapezoid on modes spaced ``step`` in
    ``k`` integrates that oscillation to zero as long as ``step`` stays off
    the period, where it aliases to a constant. Below ``k_turn`` the modes
    go over to a spacing of ``step / k_turn`` in ``ln k`` for the low
    multipoles. The map from ``u`` is smooth, so no kink spoils the
    trapezoid's cancellation.
    """

    k = np.geomspace(k_min, k_max, 200_000)
    u = (k + k_turn * np.log(k)) / step
    return np.interp(np.linspace(u[0], u[-1], int(np.ceil(u[-1] - u[0])) + 1), u, k)
