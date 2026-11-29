"""
:mod:`discocmb.grids` provides helpers for building the wave-number, time and multipole grids over which the E-B
integration is performed, and the Bessel and Wigner tables on those grids.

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

from ._grids import Grid

__all__ = ["Grid"]
