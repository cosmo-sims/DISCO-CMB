"""Grids for a CMB computation, shaped by a fiducial cosmology.

The sources vary most at recombination and on the sound-horizon scale in
``tau``, and at the acoustic and Silk damping scales in ``k``.
:func:`cmb_tau_grid` and :func:`cmb_k_grid` put their points there. One
trajectory of the source kernel supplies these scales and the fiducial's
conformal time as a function of the scale factor
(:func:`_kernel_thermal_history`), so building the grids compiles nothing
new and integrates nothing beside the solve. :func:`cmb_grids` bundles them
into :class:`CMBGrids`, which every batch of an inference loop can share.

DISCO-EB integrates in the scale factor, so the solve saves at
``a_save``, the scale factors at which the fiducial has the conformal times
``tau_save``. Another cosmology reaches other times there, which the
projection resamples onto the shared grid
(:func:`~discocmb.transfer.resample_stencil`).
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import discoeb as eb
import numpy as np
from discoeb import A_START, H100
from scipy import integrate

from .sources import cosmology_of, fiducial, solve_sources, visibility_on_grid

SUMMARY_GRID = 2048
"""Points of the uniform ``log tau`` grid that the grid summary samples the opacity on."""

DEFAULT_CMB_ELLS = np.unique(
    np.concatenate(
        [np.arange(2, 40, 2), np.arange(40, 200, 5), np.arange(200, 2501, 50)]
    )
).astype(np.int64)
"""Default multipoles for ``C_l``."""


Z_REION_SEARCH_MAX = 30.0
"""Redshift below which to look for a reionization bump in the visibility."""


def _rho_a4(a, omega_g, omega_ur, omega_c, omega_b, omega_de):
    """Return ``rho a^4`` in units of ``omega``, so that ``a' = H100 sqrt(rho a^4)``."""

    return omega_g + omega_ur + (omega_c + omega_b) * a + omega_de * a**4


def _dtau_da(a, *dens):
    """Return ``dtau/da = 1 / a'``."""

    return 1.0 / (H100 * np.sqrt(_rho_a4(a, *dens)))


SUMMARY_K = 1.0e-3
"""Wave mode (Mpc^-1) of the single trajectory the grid summary reads the opacity from."""


@functools.lru_cache(maxsize=64)
def _kernel_thermal_history(
    cosmology, model, n_grid: int = SUMMARY_GRID, n_save: int = 1000
):
    """Return ``(tau, a, opacity)`` of the fiducial on ``n_grid`` logarithmic points of the scale factor.

    One trajectory of :func:`~discocmb.sources.solve_sources` records the
    opacity ``kappa'``, reionization included, and the conformal time, whose
    last value is the conformal age. It reuses the spectra's kernel, so
    nothing new compiles. The kernel's save grid has ``n_save`` points and
    always starts at ``A_START``, so the loop reads ``n_save - 1`` points
    per launch.
    """

    a_grid = np.geomspace(A_START, 1.0, n_grid)
    tau, opacity = np.empty(n_grid), np.empty(n_grid)
    # the launch's own first save is the grid's first point
    for c0 in range(1, n_grid, n_save - 1):
        chunk = a_grid[c0 : c0 + n_save - 1]
        saves = np.full(n_save, chunk[-1])
        saves[0] = A_START
        saves[1 : 1 + len(chunk)] = chunk
        # nudge the repeated points past the chunk so they strictly increase
        saves[1 + len(chunk) :] *= 1.0 + np.arange(1, n_save - len(chunk)) * 1.0e-9
        values = solve_sources(
            cosmology_of(cosmology, model), np.asarray([SUMMARY_K]), saves
        )
        channels = np.asarray(values[0, :, 0, :])  # (7, n_save)
        opacity[0], tau[0] = channels[4, 0], channels[6, 0]
        opacity[c0 : c0 + len(chunk)] = channels[4, 1 : 1 + len(chunk)]
        tau[c0 : c0 + len(chunk)] = channels[6, 1 : 1 + len(chunk)]
    return tau, a_grid, opacity


def _cmb_grid_summary(cosmology, model) -> dict[str, float]:
    return _grid_summary(cosmology, model)


@functools.lru_cache(maxsize=4096)
def _grid_summary(cosmology, model) -> dict[str, float]:
    """Return the scales that shape the ``k`` and ``tau`` grids.

    ``tau_star`` is the visibility peak and ``delta_tau_rec`` its Gaussian
    width. ``r_s``, the sound horizon at recombination, sets the acoustic
    period in ``k``, and the Silk damping wavenumber ``k_D`` sets the
    envelope.
    """

    # omega_g, omega_ur, omega_c, omega_b, omega_de: the first five directed inputs
    dens = tuple(
        float(x) for x in eb.directed_inputs(cosmology_of(cosmology, model))[0, :5]
    )
    tau_grid, a_vals, opacity = _kernel_thermal_history(cosmology, model)
    tau0 = float(tau_grid[-1])

    _, vis, _ = visibility_on_grid(tau_grid, opacity, tau_grid, float(tau0))
    peak = int(np.argmax(vis))
    tau_star = float(tau_grid[peak])
    a_star = float(a_vals[peak])

    half = 0.5 * float(vis[peak])
    left = float(np.interp(half, vis[: peak + 1], tau_grid[: peak + 1]))
    right = float(np.interp(half, vis[peak:][::-1], tau_grid[peak:][::-1]))
    delta_tau_rec = max((right - left) / (2.0 * np.sqrt(2.0 * np.log(2.0))), 1.0)

    omega_g, omega_ur, omega_c, omega_b, _ = dens
    tau_eq = float(
        np.interp((omega_g + omega_ur) / (omega_c + omega_b), a_vals, tau_grid)
    )

    # Comoving sound horizon r_s = int c_s dtau = int_0^{a_star} da / (a' sqrt(3(1+R))),
    # with a' = H100 sqrt(rho a^4) and R = 3 rho_b / (4 rho_g).
    def sound_integrand(ap):
        r = 0.75 * omega_b * ap / omega_g
        return 1.0 / (H100 * np.sqrt(3.0 * _rho_a4(ap, *dens) * (1.0 + r)))

    r_s = float(integrate.quad(sound_integrand, 0.0, a_star, limit=200)[0])

    # Silk damping scale from the photon diffusion length.
    a_silk = np.linspace(max(float(a_vals[0]), 1.0e-8), a_star, 5000)
    opacity_silk = np.maximum(np.interp(a_silk, a_vals, opacity), 1.0e-30)
    r = 0.75 * omega_b * a_silk / omega_g
    integrand_d = (
        (r**2 + 16.0 * (1.0 + r) / 15.0)
        / (6.0 * (1.0 + r) ** 2 * opacity_silk)
        * _dtau_da(a_silk, *dens)
    )
    k_D = float(1.0 / np.sqrt(np.trapezoid(integrand_d, a_silk)))

    # Find the reionization bump in the visibility when z_re > 0. Without
    # one, fall back to a broad late-time bump for the save grid's weight.
    post_rec = a_vals > 1.0 / (1.0 + Z_REION_SEARCH_MAX)
    if np.any(post_rec) and np.max(np.where(post_rec, vis, 0.0)) > 1.0e-3 * vis[peak]:
        reion_idx = int(np.argmax(np.where(post_rec, vis, 0.0)))
        tau_reion = float(tau_grid[reion_idx])
        delta_tau_reion = max(0.03 * tau0, 80.0)
    else:
        tau_reion = 0.6 * tau0
        delta_tau_reion = 0.05 * tau0

    out = {
        "tau0": float(tau0),
        "tau_start": float(tau_grid[0]),
        "tau_eq": tau_eq,
        "tau_star": tau_star,
        "delta_tau_rec": delta_tau_rec,
        "tau_reion": tau_reion,
        "delta_tau_reion": delta_tau_reion,
        "r_s": r_s,
        "k_D": k_D,
    }
    return out


def _resample_from_density(x, density, n):
    """Return ``n`` points drawn from ``x`` in proportion to ``density``."""

    cdf = np.cumsum(density) * (x[1] - x[0])
    cdf -= cdf[0]
    cdf /= cdf[-1]
    return np.interp(np.linspace(0.0, 1.0, n), cdf, x)


def cmb_k_grid(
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
    summary = _cmb_grid_summary(cosmology, model)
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


def cmb_tau_grid(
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
    s = _cmb_grid_summary(*fiducial(cosmology))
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


def scale_factors_at(cosmology, tau) -> np.ndarray:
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


class CMBGrids(NamedTuple):
    """Grids of one CMB computation, shaped by a fiducial cosmology.

    ``k_values`` holds the solved wave modes, ``k_fine`` the quadrature grid
    the sources get refined onto, ``ells`` the multipoles, ``tau_save`` the
    fiducial's conformal times of the saves and ``a_save`` its scale factors
    there, which the solve saves at. :func:`cmb_grids` builds them. Passing
    them to :func:`~discocmb.main.compute_cl_power_spectrum_batch` keeps one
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


def cmb_grids(
    cosmology,
    *,
    k_values: np.ndarray | None = None,
    ells: np.ndarray | None = None,
    n_save: int = 1000,
    n_k_fine: int = 1500,
    k_fine_values: np.ndarray | None = None,
) -> CMBGrids:
    """Return :class:`CMBGrids` shaped by ``cosmology``, to reuse across batches.

    ``cosmology`` is one fiducial DISCO-EB cosmology,
    ``discoeb.LCDM(omega_b=..., ...)`` or ``cosmologies[0]``.

    Nearby cosmologies share where their sources vary, so one fiducial's grids
    serve them all. Fixed grids let
    :func:`~discocmb.transfer.projection_operator` build the Bessel table and
    ``ln k`` refinement matrix once instead of spending 0.3 s per batch.

    Every cosmology is saved at the same scale factors, from the start of
    the solve to today, so none needs a margin: its sources are resampled
    from its own conformal times onto the fiducial's ``chi`` grid. The
    further its conformal age lies from the fiducial's, the less of the
    grid's resolution sits on its recombination (2.7e-4 in ``D_l`` at 1
    percent, 1.0e-3 at 2 percent and 4.4e-3 at 5 percent, measured with the
    constant shift this resampling generalises).
    """

    one = cosmology
    if k_values is None:
        k_values = cmb_k_grid(one, n=128, mode="ode")
    if ells is None:
        ells = DEFAULT_CMB_ELLS
    k_values = np.asarray(k_values, dtype=np.float64)
    ells = np.asarray(ells, dtype=np.int64)
    tau_save = cmb_tau_grid(one, k_values, n_save)
    a_save = scale_factors_at(one, tau_save)
    if k_fine_values is None:
        k_fine = cmb_k_grid(
            one,
            n=n_k_fine,
            mode="cl",
            k_min=float(k_values[0]),
            k_max=float(k_values[-1]),
            ell_max=int(np.max(ells)),
        )
    else:
        k_fine = np.asarray(k_fine_values, dtype=np.float64)
    return CMBGrids(k_values, ells, k_fine, tau_save, a_save)
