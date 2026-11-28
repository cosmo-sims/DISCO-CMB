"""Grids for a CMB computation, shaped by a fiducial cosmology.

The sources vary most at recombination and on the sound-horizon scale in
``tau``, and at the acoustic and Silk damping scales in ``k``.
:func:`tau_grid` and :func:`k_grid` put their points there. One
trajectory of the source kernel supplies these scales and the fiducial's
conformal time as a function of the scale factor
(``_summary._kernel_thermal_history``), so building the grids compiles
nothing new and integrates nothing beside the solve.
:meth:`Grids.from_fiducial` bundles them into :class:`Grids`, which every
batch of an inference loop can share. :func:`solve_modes` and
:func:`quadrature_modes` are :class:`~discocmb.Pipeline`'s modes.

DISCO-EB integrates in the scale factor, so the solve saves at
``a_save``, the scale factors at which the fiducial has the conformal times
``tau_save``. Another cosmology reaches other times there, which the
projection resamples onto the shared grid
(:func:`~discocmb.transfer.resample_stencil`).
"""

from ._grids import (
    DEFAULT_CMB_ELLS,
    K_LOW,
    LOW_STEP,
    Grids,
    k_grid,
    quadrature_modes,
    scale_factors,
    solve_modes,
    tau_grid,
)

__all__ = [
    "DEFAULT_CMB_ELLS",
    "K_LOW",
    "LOW_STEP",
    "Grids",
    "k_grid",
    "quadrature_modes",
    "scale_factors",
    "solve_modes",
    "tau_grid",
]
