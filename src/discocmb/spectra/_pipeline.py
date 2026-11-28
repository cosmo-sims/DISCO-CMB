"""Unlensed and lensed TT, TE and EE for inference: :class:`Pipeline`."""

from __future__ import annotations

import functools
import glob
import hashlib
import importlib.util
import math
import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .._cosmology import as_cosmologies, fiducial
from .._numerics import curvature_band
from ..grids import Grids, k_grid, quadrature_modes, solve_modes
from ..lensing import LensingTables, every_ell, lensed_spectra, lensing_tables
from ..sources import (
    SOURCE_KEEP,
    polarization_weights,
    solve_sources,
    weighted_channels,
)
from ..transfer import (
    exact_lensing_operator,
    k_band,
    lensing_transfer,
    limber_k,
    limber_spline,
    projection_operator,
    resample_stencil,
    stretched_projection,
)
from ._unlensed import lensing_potential_spectrum, weighted_spectra

L_MAX = 3400
"""Multipole the lensing sums run to. The lensed spectra are good to ~2500."""

ELL_NODES = np.unique(
    np.concatenate(
        [
            np.arange(2, 30),
            np.arange(30, 40, 2),
            np.arange(40, 260, 10),
            np.arange(260, 2620, 40),
            np.arange(2620, L_MAX, 80),
            [L_MAX],
        ]
    )
).astype(np.int64)
"""Multipoles of the unlensed spectra.

Every multipole through the reionization bump, where EE and TE turn from one
``l`` to the next, steps of 10 across the first EE trough (``l ~ 217``, which
steps of 40 miss by 1.3 percent), then the acoustic peaks at CLASS's own
spacing, and coarser past ``l = 2620``, where the spectra only feed the
lensing sums."""

ELL_NODES_PP = np.unique(np.round(np.geomspace(2, L_MAX, 40)).astype(np.int64))
"""Multipoles of the lensing potential."""

K_MIN, K_MAX_CMB, K_MAX_LENSING = 1.0e-5, 0.4, 3.0
"""Wave numbers (Mpc^-1): the first mode, the last of the temperature and
polarization transfer functions, and the last of the lensing potential."""

LENSING_MODES = np.geomspace(K_MAX_CMB, K_MAX_LENSING, 17)[1:]
"""Modes beyond ``K_MAX_CMB`` that the lensing potential needs.

The Limber integral reads the Weyl potential at ``k = (l + 1/2) / chi`` and
drops what lies beyond the solved modes: with modes to 1.2 / Mpc that is
everything nearer than ``z ~ 0.5`` at ``l = 2300``, and ``C_l^pp`` comes
out 1.3 percent low there (0.3 percent with modes to 3 / Mpc)."""

LIMBER_L_MIN = 30
"""First multipole of the lensing potential's Limber integral.

The exact projection integrates ``j_l(k chi)`` on the save grid, coarse at
late times, and degrades with ``l``. The Limber approximation is good to
``(l + 1/2)^-2``. :data:`~discocmb.transfer.LIMBER_LMIN`'s 200 leaves the
exact projection 0.8 percent off."""

K_LATE, Z_LATE = 0.02, 40.0
"""Modes above ``K_LATE`` (a cosine taper to ``2 K_LATE``) keep their sources until ``Z_LATE`` only.

The save grid is tens to hundreds of Mpc apart after recombination. A mode
with ``k chi >> l`` oscillates many times between two saves there, and its
late sources, which cancel along the line of sight, alias into ``Theta_l``
instead: the Doppler source of a reionization at ``z = 10.4`` put 2 percent
into TT at ``l = 2500``. What reionization and the late ISW effect add lies
at ``l < 100``, ``k < 0.01 / Mpc``."""

K_CHUNK = 256
"""Quadrature modes per chunk of the Bessel tables."""

A_VISIBLE = 5.5e-4
"""Scale factor before which no source is visible: ``exp(-kappa) < e^-100``."""

K_MAX_EXACT = 1.2
"""Last mode (Mpc^-1) of the lensing potential's exact projection."""

LENSING_BETA_MAX = np.pi / 16.0
"""Largest angle of the lensing sums (:func:`~discocmb.lensing_tables`'s default is ``pi / 8``)."""

LENSING_RADIATION_WEIGHT = 0.01
"""Error weight of the radiation of the modes above ``K_MAX_CMB``."""

PRIMORDIAL_A_S, PRIMORDIAL_N_S = 1.0e-10 * math.exp(3.0), 1.0
"""The primordial spectrum :meth:`Pipeline.transfers` solves with.

The solve is linear in the primordial spectrum, which
:meth:`Pipeline.spectra_of` applies. A fixed one keeps the solve and the
projection free of ``A_s`` and ``n_s``, for a program that reuses them
when only those change."""


def _sources_digest(*settings) -> str:
    """Return a digest of ``settings`` and of the sources of DISCO-CMB, DISCO-EB and modax."""

    h = hashlib.sha256(repr(settings).encode())
    folders = [str(Path(__file__).resolve().parents[1])]
    for name in ("discoeb", "modax"):
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            folders.extend(spec.submodule_search_locations)
    for folder in folders:
        for path in sorted(
            glob.glob(os.path.join(folder, "**", "*.py"), recursive=True)
        ):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:20]


def _error_weights(model, overrides=None) -> dict:
    """Return ``{state name: weight}``: the polarization weights, ``overrides`` over them, then the radiation's above ``K_MAX_CMB``.

    The modes above ``K_MAX_CMB`` feed the lensing potential only, through
    the Weyl potential long after recombination. The solve need not resolve
    their photon and neutrino hierarchies as it does the CMB modes': a smaller error
    weight, :data:`LENSING_RADIATION_WEIGHT`, lets those trajectories, the
    longest of a launch, take the steps the matter needs. A weight is a
    number or a function of the wave numbers, as DISCO-EB takes it.
    """

    weights = {**polarization_weights(model), **(overrides or {})}

    def radiation(k, inner=None):
        if inner is None:
            base = np.ones_like(np.asarray(k, dtype=np.float64))
        else:
            base = inner(k) if callable(inner) else np.full(np.shape(k), float(inner))
        return np.where(np.asarray(k) > K_MAX_CMB, LENSING_RADIATION_WEIGHT, base)

    for name in model.state_names():
        if name.split("_")[0] in ("F", "E", "N", "psi"):
            weights[name] = functools.partial(radiation, inner=weights.get(name))
    return weights


def _spans(k_fine, a_save, chi_max, chi_star):
    """Return chunks ``(f0, f1, t0, t1, l0, l1)`` of the quadrature modes, with the saves and multipole nodes each needs.

    No source is visible before :data:`A_VISIBLE` (the optical depth to
    today is above a hundred there), so no chunk holds earlier saves. The
    modes from ``2 K_LATE`` on have their sources cut after ``Z_LATE``, so
    their chunks end at the last save before it. Most saves are late ones,
    for the lensing potential: this leaves the projection 40 percent of the
    products of the full ``(mode, save)`` grid.

    The integral over ``k`` reads a multipole's transfer function on its
    band of modes only (:func:`~discocmb.transfer.k_band`), so a chunk
    holds the nodes ``l0:l1`` whose band reaches one of its modes.
    """

    t_first = int(np.searchsorted(a_save, A_VISIBLE))
    t_late = int(np.searchsorted(a_save, 1.0 / (1.0 + Z_LATE), side="right"))
    f_split = int(np.searchsorted(k_fine, 2.0 * K_LATE))
    spans = [
        (f0, min(f0 + K_CHUNK, f_split), t_first, len(a_save))
        for f0 in range(0, f_split, K_CHUNK)
    ]
    spans += [
        (f0, min(f0 + K_CHUNK, len(k_fine)), t_first, t_late)
        for f0 in range(f_split, len(k_fine), K_CHUNK)
    ]
    band = np.asarray(
        k_band(
            np.asarray(ELL_NODES, dtype=np.float64),
            np.asarray(k_fine),
            chi_max,
            chi_star,
        )
    )  # (l, f)
    out = []
    for f0, f1, t0, t1 in spans:
        used = np.flatnonzero(band[:, f0:f1].any(axis=1))
        out.append((f0, f1, t0, t1, int(used[0]), int(used[-1]) + 1))
    return tuple(out)


class Pipeline:
    """Cosmologies to unlensed and lensed TT, TE and EE, as one traceable program of fixed operators.

    ``fiducial`` is the DISCO-EB cosmology that shapes the grids, and every
    batch is a list of cosmologies of its model. :meth:`spectra` takes the
    operators :attr:`ops` as an argument, gigabytes of Bessel and Wigner
    tables: a jitted function that closed over them would carry them as
    constants of its program, while as arguments they stay device buffers
    that every call, and a sampler's loop, reads in place.

    ``k_values`` are the wave modes to solve (1/Mpc). Those up to
    :data:`K_MAX_CMB` feed the temperature and polarization transfer
    functions, those up to :data:`K_MAX_LENSING` the lensing potential, and
    the pipeline adds the lensing modes past the last one given. Without
    ``k_values`` the modes are :func:`~discocmb.grids.k_grid`'s ``n_k``,
    with uniform steps at low ``k`` (:func:`~discocmb.grids.solve_modes`),
    plus 16 for lensing.

    Five settings differ from :func:`~discocmb.cmb_power_spectra`'s, each
    because that one left more than 0.5 percent against CLASS: the ``C_l``
    quadrature runs on :func:`~discocmb.grids.quadrature_modes` (1500 modes
    left the damping tail of TT 3 percent off), the ``chi`` grid stretches
    per cosmology (:func:`~discocmb.transfer.stretched_projection`), the
    modes above :data:`K_LATE` drop their late sources, the low modes take
    uniform steps and the multipoles are :data:`ELL_NODES`. The lensing
    potential is the Limber integral from :data:`LIMBER_L_MIN`.

    The lensing runs in single precision, ``lensing_chunk`` cosmologies at a
    time: only the lensing correction goes through the quadrature, so double precision
    moves the lensed spectra by 2e-6 and costs 55 ms of a batch of 128. The
    modes above :data:`K_MAX_CMB` feed the lensing potential only, and their
    photon and neutrino hierarchies carry the error weight
    :data:`LENSING_RADIATION_WEIGHT`: at 0.01 the lensing potential moves by
    2e-5 and the solve, whose longest trajectories they are, takes 58 ms in
    place of 73. A caller's ``error_weights`` (``{state name: weight}``) go
    over the polarization weights (:func:`~discocmb.sources.polarization_weights`),
    and this weight over both. ``extrapolate_above`` leaves the modes past
    it unsolved instead and continues the last two (5e-5 at 1.2 / Mpc).

    ``cache_dir`` keeps the grids and operators, 17 s of host work and a
    thermal-history solve, on disk under a digest of everything that sets
    them, the installed sources of DISCO-CMB, DISCO-EB and modax included.

    Spectra are ``C_l`` in muK^2 at ``l = 0..L_MAX``: ``unlensed`` and
    ``lensed`` ``(n, 3, L_MAX + 1)`` in the order ``tt, te, ee``, and ``pp``
    ``(n, L_MAX + 1)``. Calling the instance on a list of cosmologies runs
    :meth:`spectra` jitted, on :attr:`ops`.
    """

    def __init__(
        self,
        fiducial_cosmology,
        *,
        k_values=None,
        n_k: int = 128,
        n_save: int = 600,
        k_fine_step: float = 1.9e-4,
        lensing_chunk: int = 32,
        extrapolate_above: float | None = None,
        cache_dir: str | None = None,
        **solve_kwargs,
    ):
        parameters, model = fiducial(fiducial_cosmology)
        (fid,) = as_cosmologies(fiducial_cosmology)
        self.model = model
        solve_kwargs["error_weights"] = _error_weights(
            model, solve_kwargs.get("error_weights")
        )
        self.solve_kwargs = solve_kwargs
        self.lensing_chunk = int(lensing_chunk)
        self._jitted = jax.jit(self.spectra)
        cached = None
        if cache_dir is not None:
            described = (
                parameters,
                model.name,
                sorted(dict(model.settings).items()),
                None if k_values is None else np.asarray(k_values).tolist(),
                n_k,
                n_save,
                k_fine_step,
                extrapolate_above,
            )
            cached = os.path.join(cache_dir, _sources_digest(*described) + ".pkl")
            if os.path.exists(cached):
                with open(cached, "rb") as f:
                    state = pickle.load(f)
                ops = state.pop("ops")
                self.__dict__.update(state)
                self.ops = jax.tree.map(jnp.asarray, ops)
                return
        if k_values is None:
            k_cmb = k_grid(fid, n=n_k, mode="ode", k_min=K_MIN, k_max=K_MAX_CMB)
            k_cmb = solve_modes(k_cmb)
            k_all = np.sort(np.concatenate([k_cmb, LENSING_MODES]))
        else:
            k_all = np.unique(np.asarray(k_values, dtype=np.float64))
            k_all = k_all[k_all <= K_MAX_LENSING]
            # the lensing potential needs modes past where a CMB code's own stop
            k_all = np.concatenate(
                [k_all, LENSING_MODES[LENSING_MODES > 1.05 * k_all[-1]]]
            )
            k_cmb = k_all[k_all <= K_MAX_CMB]
        # The CMB modes shape the fine k grid and the save grid. The lensing
        # modes only extend the range of the solve.
        k_fine = quadrature_modes(k_cmb[0], k_cmb[-1], k_fine_step)
        grids = Grids.from_fiducial(
            fid, k_values=k_cmb, ells=ELL_NODES, n_save=n_save, k_fine_values=k_fine
        )
        self.grids = grids._replace(k_values=k_all)
        self.k_values = k_all
        # ``extrapolate_above``: the solve skips the modes past it. Their Weyl potential, which only the Limber
        # integral reads, at z < 1, continues the last two solved modes as k^2 phi = A + B ln k, the form of
        # the matter transfer function well inside the horizon at equality.
        self.n_solved = (
            len(k_all)
            if extrapolate_above is None
            else int(np.sum(k_all <= extrapolate_above))
        )
        k_solved = self.k_solved = k_all[: self.n_solved]
        tau_save, tau0 = grids.tau_save, grids.tau_end
        # The Bessel tables in chunks of K_CHUNK quadrature modes, each a device buffer of its own: a compiled
        # program copies a slice of an argument, and a copy of half the table does not fit beside it. Uncached,
        # since the cache would keep the unsplit table alive.
        operator = projection_operator(
            ELL_NODES, k_solved, grids.k_fine, tau_save, tau0, jnp.float32, cache=False
        )
        lnk_weights = operator.lnk_weights
        # The save nearest the fiducial's visibility peak, where the save grid is densest.
        self.i_star = int(np.argmin(np.diff(tau_save)))
        self.chi_star = float(tau0 - tau_save[self.i_star])
        self.spans = _spans(
            np.asarray(grids.k_fine),
            np.asarray(grids.a_save),
            float(tau0 - tau_save[0]),
            self.chi_star,
        )
        bessel = tuple(
            jnp.array(operator.bessel[f0:f1, l0:l1, :, t0:t1])
            for f0, f1, t0, t1, l0, l1 in self.spans
        )
        bessel_e = tuple(
            jnp.array(operator.bessel_e[f0:f1, l0:l1, t0:t1])
            for f0, f1, t0, t1, l0, l1 in self.spans
        )
        del operator
        chi = tau0 - tau_save
        exact = exact_lensing_operator(
            ELL_NODES_PP[ELL_NODES_PP < LIMBER_L_MIN],
            k_all,
            tau_save,
            tau0,
            jnp.float32,
        )
        limber_weights = limber_spline(
            ELL_NODES_PP[ELL_NODES_PP >= LIMBER_L_MIN], k_all, chi
        )
        k_chi = jnp.asarray(limber_k(ELL_NODES_PP[ELL_NODES_PP >= LIMBER_L_MIN], chi))
        # The exact projection of the lensing potential integrates j_l(k chi) on the save grid, which the modes
        # added for the Limber multipoles alias on: they carry nothing at these l, so the operator leaves them out.
        exact = exact * jnp.asarray(k_all <= K_MAX_EXACT, exact.dtype)[None, :, None]
        # the lensing correlation functions on the angles below LENSING_BETA_MAX, in single precision
        tables = lensing_tables(L_MAX, dtype=jnp.float32, beta_max=LENSING_BETA_MAX)
        # After Z_LATE the modes above K_LATE drop their sources (see the constants).
        late = jnp.asarray(grids.a_save > 1.0 / (1.0 + Z_LATE))
        taper = 0.5 * (
            1.0
            + jnp.cos(
                jnp.pi
                * jnp.clip(
                    jnp.log(jnp.asarray(grids.k_fine) / K_LATE) / jnp.log(2.0), 0.0, 1.0
                )
            )
        )
        keep = jnp.where(late[None, :], taper[:, None], 1.0).astype(
            jnp.float32
        )  # (n_k_fine, n_chi)
        # The natural cubic spline in ln k through the solved modes: the band of its second-derivative operator.
        knots = jnp.log(jnp.asarray(k_solved))
        curvature = jnp.asarray(curvature_band(np.log(np.asarray(k_solved))))
        # The splines onto every multipole are linear in the spectra at the nodes: one matrix each,
        # in place of a tridiagonal solve per call (a host-driven loop of a few hundred tiny kernels).
        every = jnp.asarray(
            np.asarray(every_ell(ELL_NODES, np.eye(len(ELL_NODES)), L_MAX)).T
        )
        every_pp = jnp.asarray(
            np.asarray(
                every_ell(ELL_NODES_PP, np.eye(len(ELL_NODES_PP)), L_MAX, power=2)
            ).T
        )
        self.ops = {
            "every_ell": every,
            "every_ell_pp": every_pp,
            "lnk_knots": knots,
            "lnk_curvature": curvature,
            "bessel": bessel,
            "bessel_e": bessel_e,
            "keep": keep,
            "lnk_weights": lnk_weights,
            "lensing_exact": exact,
            "limber_weights": limber_weights,
            "k_chi": k_chi,
            "tables": tuple(tables),
        }
        if cached is not None:
            os.makedirs(os.path.dirname(cached), exist_ok=True)
            state = {
                name: getattr(self, name)
                for name in (
                    "grids",
                    "k_values",
                    "n_solved",
                    "k_solved",
                    "i_star",
                    "chi_star",
                    "spans",
                )
            }
            state["grids"] = type(self.grids)(
                *(np.asarray(x) if hasattr(x, "shape") else x for x in self.grids)
            )
            state["ops"] = jax.tree.map(np.asarray, self.ops)
            with open(cached + ".tmp", "wb") as f:
                pickle.dump(state, f, protocol=5)
            os.replace(cached + ".tmp", cached)

    def transfers(self, ops: dict, cosmologies) -> dict:
        """Return the solve's share of the spectra, every array free of the primordial spectrum.

        ``cosmologies`` is a list of cosmologies of :attr:`model`. The solve
        ignores their ``A_s`` and ``n_s`` (:data:`PRIMORDIAL_A_S`). Returns
        ``theta`` and ``theta_e`` ``(f, l, n)`` at the quadrature modes, their
        ``band`` ``(l, f)``, the stretch ``scale`` ``(n,)``, the lensing
        potential's ``theta_psi`` and ``limber``, and ``T_cmb`` ``(n,)``.
        :meth:`spectra_of` turns them into spectra for any primordial
        spectrum.
        """

        g = self.grids
        batch = as_cosmologies(cosmologies)
        T_cmb = jnp.stack(
            [jnp.asarray(c.to_dict()["T_cmb"], jnp.float64) for c in batch]
        )
        batch = [c.replace(A_s=PRIMORDIAL_A_S, n_s=PRIMORDIAL_N_S) for c in batch]
        # 1. Sources: one launch keeps the channels at every save.
        values = solve_sources(
            batch, self.k_solved, g.a_save, **dict(self.solve_kwargs)
        )
        channels, tau = (
            weighted_channels(values),
            values[:, SOURCE_KEEP.index("tau"), 0],
        )
        tau_save = jnp.asarray(g.tau_save)
        k_fine = jnp.asarray(g.k_fine)
        # Each cosmology's distance to the scale factor of the fiducial's visibility peak. Recombination is
        # within a part in a thousand of that scale factor in every cosmology, and unlike the peak of the
        # saved visibility this distance is smooth in the parameters.
        chi_star = tau[:, -1] - tau[:, self.i_star]
        scale = chi_star / self.chi_star
        # 2. Line-of-sight integration on the fiducial's chi grid, stretched by ``scale``.
        idx, w = resample_stencil(tau / scale[:, None], tau_save, g.tau_end)
        band = k_band(
            jnp.asarray(ELL_NODES, dtype=jnp.float64),
            k_fine,
            float(g.tau_end - g.tau_save[0]),
            self.chi_star,
        )
        theta, theta_e = stretched_projection(
            channels,
            tau,
            idx,
            w,
            band,
            scale,
            jnp.log(k_fine),
            ops["lnk_knots"],
            ops["lnk_curvature"],
            ops["keep"],
            ops["bessel"],
            ops["bessel_e"],
            self.spans,
        )
        # 3. The lensing potential's transfer from the saved Weyl potential, on the unstretched grid: its
        # kernel is broad in chi.
        shift_idx, shift_w = resample_stencil(tau, tau_save, g.tau_end)
        weyl = channels[:, 3]
        if self.n_solved < len(self.k_values):
            k_last, k_before = self.k_solved[-1], self.k_solved[-2]
            last, before = (
                k_last**2 * weyl[:, -1],
                k_before**2 * weyl[:, -2],
            )  # (n, n_save)
            slope = (last - before) / np.log(k_last / k_before)
            k_more = jnp.asarray(self.k_values[self.n_solved :])[None, :, None]
            more = (
                last[:, None] + slope[:, None] * jnp.log(k_more / k_last)
            ) / k_more**2
            weyl = jnp.concatenate([weyl, more], axis=1)
        theta_psi, limber = lensing_transfer(
            weyl,
            shift_idx,
            shift_w,
            g.tau_end - tau_save,
            chi_star,
            ops["lensing_exact"],
            ops["limber_weights"],
            ops["k_chi"],
        )
        return {
            "theta": theta,
            "theta_e": theta_e,
            "band": band,
            "scale": scale,
            "theta_psi": theta_psi,
            "limber": limber,
            "T_cmb": T_cmb,
        }

    def unlensed(self, ops: dict, transfers: dict, primordial, *, single: bool = True):
        """Return the unlensed TT, TE and EE ``(n, 3, L_MAX + 1)`` in muK^2 for the primordial spectrum ``primordial``.

        ``primordial(k)`` returns ``P_R`` at wave numbers ``k`` of shape
        ``(n, ...)``, one row per cosmology (:meth:`power_law`). The
        stretched quadrature mode ``k_fine`` stands for the wave number
        ``k_fine / scale``. The splines onto every multipole run in single
        precision, as the lensing holds the spectra: in double the product ran
        at a 64th of the rate on consumer GPUs, 0.6 ms of a batch of 128 (5e-8
        of the peak). ``single=False`` runs them in double, for a caller that
        differences spectra: the paper's basis of lensing corrections divides
        a difference by 0.05, and single precision moves it by 1e-5.
        """

        t = transfers
        k = jnp.asarray(self.grids.k_fine)[None, :] / t["scale"][:, None]  # (n, f)
        cl = weighted_spectra(
            t["theta"],
            t["theta_e"],
            t["band"],
            t["scale"],
            primordial(k) * ops["lnk_weights"],
        )
        norm = ((t["T_cmb"] * 1.0e6) ** 2)[:, None]
        if not single:
            return jnp.stack([(c * norm) @ ops["every_ell"].T for c in cl], axis=1)
        every = ops["every_ell"].T.astype(jnp.float32)
        highest = jax.lax.Precision.HIGHEST
        return jnp.stack(
            [
                jnp.matmul(
                    (c * norm).astype(jnp.float32), every, precision=highest
                ).astype(jnp.float64)
                for c in cl
            ],
            axis=1,
        )

    def lensing_potential(self, ops: dict, transfers: dict, primordial):
        """Return ``C_l^{psi psi}`` ``(n, L_MAX + 1)`` for the primordial spectrum ``primordial`` (see :meth:`unlensed`)."""

        t = transfers
        n = t["scale"].shape[0]
        k_values = jnp.asarray(self.k_values)
        p_k = primordial(jnp.broadcast_to(k_values, (n,) + k_values.shape))
        p_chi = primordial(jnp.broadcast_to(ops["k_chi"], (n,) + ops["k_chi"].shape))
        cl_pp = lensing_potential_spectrum(
            t["theta_psi"], t["limber"], k_values, p_k, p_chi
        )
        return cl_pp @ ops["every_ell_pp"].T

    def lens(self, ops: dict, unlensed, pp):
        """Return the lensed TT, TE and EE ``(m, 3, L_MAX + 1)`` of ``unlensed`` ``(m, 3, L_MAX + 1)`` and ``pp`` ``(m, L_MAX + 1)``."""

        out = lensed_spectra(
            unlensed[:, 0],
            unlensed[:, 1],
            unlensed[:, 2],
            pp,
            LensingTables(*ops["tables"]),
            chunk=min(self.lensing_chunk, unlensed.shape[0]),
        )
        return jnp.stack([out.tt, out.te, out.ee], axis=1)

    def spectra_of(self, ops: dict, transfers: dict, primordial) -> dict:
        """Return ``{unlensed, pp, lensed}`` of :meth:`transfers` for the primordial spectrum ``primordial``."""

        unlensed = self.unlensed(ops, transfers, primordial)
        pp = self.lensing_potential(ops, transfers, primordial)
        return {"unlensed": unlensed, "pp": pp, "lensed": self.lens(ops, unlensed, pp)}

    def spectra(self, ops: dict, cosmologies) -> dict:
        """Return ``{unlensed, pp, lensed}`` of ``cosmologies`` given the operators ``ops``.

        Traceable, and differentiable in the cosmologies' parameters.
        """

        batch = as_cosmologies(cosmologies)
        params = [c.to_dict() for c in batch]
        A_s, n_s, k_p = (
            jnp.stack([jnp.asarray(p[key]) for p in params])
            for key in ("A_s", "n_s", "k_p")
        )
        return self.spectra_of(
            ops, self.transfers(ops, batch), self.power_law(A_s, n_s, k_p)
        )

    @staticmethod
    def power_law(A_s, n_s, k_pivot):
        """Return ``P_R(k) = A_s (k / k_pivot)^(n_s - 1)`` as a function of ``k`` ``(n, ...)``, for :meth:`spectra_of`.

        ``A_s``, ``n_s`` and ``k_pivot`` are numbers or ``(n,)``, one per cosmology.
        """

        A_s, n_s, k_pivot = (jnp.asarray(v) for v in (A_s, n_s, k_pivot))

        def primordial(k):
            shape = (-1,) + (1,) * (k.ndim - 1)
            row = [jnp.reshape(v, shape) for v in (A_s, n_s, k_pivot)]
            return row[0] * (k / row[2]) ** (row[1] - 1.0)

        return primordial

    def __call__(self, cosmologies) -> dict:
        return self._jitted(self.ops, as_cosmologies(cosmologies))
