"""Grids for a CMB computation, shaped by a fiducial cosmology, and the operators on them.

The sources vary most at recombination and on the sound-horizon scale in
``tau``, and at the acoustic and Silk damping scales in ``k``.
:func:`tau_grid` and :func:`k_grid` put their points there. One
trajectory of the source kernel supplies these scales and the fiducial's
conformal time as a function of the scale factor
(``_summary._kernel_thermal_history``), so building the grid compiles
nothing new and integrates nothing beside the solve.

:meth:`Grid.from_fiducial` adds everything else that depends on the
fiducial only: the Bessel tables of the projection
(:func:`projection_tables`, in chunks of :func:`spans`), the lensing
potential's exact and Limber operators, the Wigner tables of the lensing
sums (:func:`lensing_tables`) and the spline matrices onto every multipole.
Every batch of an inference loop shares them.

DISCO-EB integrates in the scale factor, so the solve saves at ``a_save``,
the scale factors at which the fiducial has the conformal times
``tau_save``. Another cosmology reaches other times there, which the
projection resamples onto the shared grid
(:func:`~discocmb.transfer.resample_stencil`).
"""

from ._grids import (
    ELL_NODES,
    K_LOW,
    K_MAX_EXACT,
    L_MAX,
    LENSING_BETA_MAX,
    LENSING_MODES,
    LIMBER_L_MIN,
    LOW_STEP,
    Grid,
    k_grid,
    quadrature_modes,
    scale_factors,
    solve_modes,
    tau_grid,
)
from ._operators import (
    K_LATE,
    Z_LATE,
    exact_lensing_operator,
    k_band,
    late_taper,
    limber_k,
    limber_spline,
    projection_tables,
    spans,
)
from ._wigner import LensingTables, lensing_tables

__all__ = [
    "ELL_NODES",
    "K_LATE",
    "K_LOW",
    "K_MAX_EXACT",
    "LENSING_BETA_MAX",
    "LENSING_MODES",
    "LIMBER_L_MIN",
    "LOW_STEP",
    "L_MAX",
    "Z_LATE",
    "Grid",
    "LensingTables",
    "exact_lensing_operator",
    "k_band",
    "k_grid",
    "late_taper",
    "lensing_tables",
    "limber_k",
    "limber_spline",
    "projection_tables",
    "quadrature_modes",
    "scale_factors",
    "solve_modes",
    "spans",
    "tau_grid",
]
