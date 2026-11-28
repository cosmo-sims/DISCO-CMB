# AGENTS.md

DISCO-CMB computes CMB angular power spectra -- unlensed TT, TE and EE by
line-of-sight integration, the lensing potential and the lensed TT, TE, EE and
BB -- for batches of cosmologies on the GPU, from DISCO-EB's
Einstein-Boltzmann solve. It was split out of DISCO-EB (`src/discoeb/cmb.py`
and `lensing.py`, whose history this repository keeps) on 2026-11-11.

## The boundary with DISCO-EB

`discocmb` imports from DISCO-EB's interface, the `discoeb` package itself
(as `import discoeb as eb`), and nothing else (`tests/test_boundary.py` checks the import statements and that
every name used is in `discoeb.__all__`).
The contract is `eb.solve_eb(cosmologies, k, a, keep=names,
extra=components)`: named quantities evaluated in the kernel at the saved
scale factors, the line-of-sight sources being the `LineOfSightSources` component
(`sources/`) passed as `extra`; error weights by state name; differentiable in
every parameter of the cosmologies, forward mode only (`jax.jvp`,
`jax.jacfwd`; modax raises on `jax.grad`), or in columns of the parameter
row passed as `inputs={name: values}` (2026-11-18; `eb.solve_inputs` gives
a cosmology's; `cmb_power_spectra(..., inputs=...)` passes them through,
the tests the five densities). DISCO-EB integrates in the scale factor with no
background pass (2026-11-17), so nothing here reads a background function:
the conformal time is a kept state, `tau` (the seventh of `SOURCE_KEEP`),
and its last value a cosmology's conformal age. A change
here that seems to need a private DISCO-EB name should add to DISCO-EB's
`__init__.py` instead. Only the white-box test
`test_sources_come_from_the_component_model` reads `discoeb.kernel`
directly.

Since 2026-11-15 a DISCO-EB model is a class and a cosmology an instance of
it, `discoeb.LCDM(omega_b=..., omega_c=..., omega_de=..., ...)` in physical
densities, or `LCDM.from_density_parameters(Omega_m=..., Omega_b=..., H_0=...,
...)` (also `LCDM_MNU`, `W0WACDM`,
`W0WACDM_MNU` or a user's class), and every solve takes one cosmology or a
list of one model's. So do the entry points here:
`cmb_power_spectra`, `transfer_functions`, `solve_sources` and
`Pipeline`'s methods take the list (`_cosmology.as_cosmologies` checks
it), `Grids.from_fiducial`, `k_grid`, `tau_grid` and `Pipeline` one
cosmology (`_cosmology.fiducial` gives its parameters as a sorted tuple,
which the grid caches key on, and its class; `_cosmology.cosmology_of`
turns the pair back into a cosmology). `polarization_weights` and
`cmb_model` take the model class. Tests holding parameter dictionaries
go through `tests/cosmologies.cosmologies_of(model, params)`, which converts
a dictionary in `Omega_m`, `Omega_b` and `H_0` (`spec.physical_parameters`)
and is `model.from_dict` over one or a list.

## Development

The project has its own uv environment (`.venv`, Python 3.13 from
`.python-version`). DISCO-EB comes from PyPI as `disco-eb`, and
modax-solvers and numba-enzyme-cuda through it. To work on both at once,
point a local `[tool.uv.sources]` entry at a DISCO-EB checkout and leave it
uncommitted. The dev group brings pytest, `classy`, ruff, ty
and pre-commit.

```bash
uv sync --extra cuda13          # or cuda12; without one JAX runs on the CPU
uv run pytest tests --benchmark-disable
uv run python examples/cmb_power_spectra_batch.py
uv run ruff format && uv run ruff check --fix
uv run ty check                 # scoped to src/discocmb by [tool.ty.src]
uv run pre-commit install       # ruff, ty, and conventional commit messages
```

The ruff and ty versions are pinned three times: in `uv.lock`, as the `rev`s
in `.pre-commit-config.yaml` and in the `env` of `lint.yml` and `types.yml`.
Bump them together.

Docs (Sphinx, MyST, autodoc, sphinx-book-theme) build in their own
environment, without the dev group; autodoc imports `discocmb` without a GPU:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-build -W docs docs/_build/html
```

`docs/` includes the README's sections between its `start:` and `end:`
markers, so edit those in the README. Keep the site under 1000 words.

CI (`.github/workflows/`) mirrors modax's: `lint`, `types`, `tests`, `docs`
(GitHub Pages) and `publish` (python-semantic-release on every push to
`main`, then PyPI by trusted publishing as `disco-cmb`; in
`cosmo-sims/DISCO-CMB` only, so a push to a fork's `main` releases
nothing). `tests` runs on the runner named
by the variable `GPU_RUNNER` (else `ubuntu-latest`, where the GPU tests
skip) and writes `discocmb-coverage.json` to the gist `COVERAGE_GIST_ID`
with the secret `GIST_TOKEN`.

The tests need a CUDA GPU and `classy` for the CLASS references; host-only:
`tests/test_boundary.py`, `tests/test_lensing.py::test_lensed_spectra_match_class_convolution`
and `tests/test_cmb.py::test_sources_come_from_the_component_model`.
`tests/cosmologies.py` holds the cosmologies shared with DISCO-EB's
`tests/test_perturbations.py`; keep the two identical. Benchmark on the GPU
only, when it is idle.

## Layout

As in DISCO-EB, the public API is what `discocmb/__init__.py` exports, six
names since 2026-11-28: `cmb_power_spectra` (the documented entry point),
`Grids`, `Spectra`, `lensed_spectra`, `lensing_tables` and `Pipeline` (the
DISCO-DJ III paper's validation and inference pipeline, moved here from
its `scripts/common/disco_spectra.py`). Each stage of the pipeline is a
subpackage of private `_` modules whose `__init__.py` exports the stage's
building blocks, which the tests import. `_cosmology.py` and
`_numerics.py` serve every stage. There is no `main.py`: the pipelines end
in `spectra`. Imports run one way. `grids` imports `sources`, `transfer`
imports `sources` and `grids`, `spectra` imports `transfer`, `lensing`
and `grids`, and `lensing` imports `_numerics` only. Names follow DISCO-EB's style: what a
function returns (`unlensed_spectra`, `k_grid`), a verb only for a solve
(`solve_sources`), no `compute_` or `_batch`.

1. **sources/** - Line-of-sight source functions and the EB solve that keeps them
   - Sources in CAMB form (monopole + ISW against `j_l`, Doppler against `j_l'`,
     quadrupole/polarization against `j_l''`), evaluated *inside* the modax
     Rodas5P launch: `solve_sources` asks `eb.solve_eb` to keep `SOURCE_KEEP`
     (`m0, m1, m2, phi, opacity, kappa`) at every save, six numbers per save
     and trajectory instead of the 50-component state, so a whole batch is
     one launch with no chunking; the visibility weighting follows on the
     device (`source_channels`). The ISW `phi'` is a centered difference of the saved potential:
     the analytic RHS derivative is exact algebra but amplifies the solver's
     state error tenfold at l=2
   - The visibility comes from a cubic spline of the tabulated opacity whose
     integral gives kappa (`visibility`). A trapezoid of kappa' on the
     ~3 Mpc save grid was 0.2 percent too large through recombination and
     lowered every C_l by 0.5 percent -- this, not RECFAST, was the "1 percent
     discrepancy" with CLASS (the gauge-invariant photon shear matches CLASS
     to 1e-4 at z=1100; P(k) to 1e-4)
   - The sources are the `LineOfSightSources` component appended to the
     perturbation model (`cmb_model(model)`): `phi` from
     the sums `delta_rho`, `momentum`, `stress` (DISCO-EB's plain convention:
     densities in units of `omega`, Ma & Bertschinger variables), the three
     CAMB-form sources from `Pi`, `alpha`, `theta_b`, `g`. `solve_eb` compiles them into its keep hook,
     for the batch and for the differentiable path alike
     (`cmb_power_spectra` passes the inputs it is given as
     `inputs=`, and the tangent is formed in the kernel, with no history
     saved), so there is one copy of the algebra and every species a model
     includes enters it. Gated against CLASS for flat
     LCDM with massless neutrinos (0.5 percent TT) and with one 0.3 eV
     neutrino (`test_power_spectra_match_class_with_massive_neutrinos`: TT
     within 1 percent, EE/TE within 2 percent; CLASS gets `T_ncdm =
     (4/11)^(1/3)`, our exact neutrino temperature, and `N_ur` = the massless
     `N_eff`)
   - The CMB solves pass `polarization_weights(model)` -- weights by
     state name -- to `solve_eb`: the
     photon quadrupole and `E_2` weighted by `clip(1/k, 1, 1e4)` in
     the error norm. At low k those moments are below the scalar
     `atol = 1e-4`, and without the weights the low multipoles of EE and TE
     are 10 to 40 percent low. The weights slow only the low-k trajectories, which are not the
     launch's critical path, so a batch of 128 costs 10 percent more than
     unweighted (0.64 s against 0.58 s). The weight was `clip(0.1/k, 1, 1000)`
     until 2026-11-03, at no cost, but left EE at l = 2 1.2 percent low
     (grids and save grid do not move it; only the error control does), and
     the end-to-end lensing test failed its 0.5 percent gate on the l = 2 EE
     lensing correction, where lensing adds 160 percent. Scalar
     `rtol = atol = 1e-5` reaches the same accuracy at 1.8x the cost, a
     scalar `atol = 1e-8` at 6x
   - Every massive-neutrino state `psi` gets weight zero (2026-11-28; until
     then `psi_q_0..2` had the polarization weight and `Pipeline`'s
     radiation wrapper gave the rest one). DISCO-EB declares the same zero,
     and naming it here keeps it with `disco-eb` 2.2.0 and under the
     wrapper. On 32 `LCDM_MNU` cosmologies (`m_nu` 0.03 to 0.3 eV) the
     `Pipeline` batch went 122 to 69 ms, unlensed and lensed TT, EE and TE
     moved by 4e-4 at most and `C_l^pp` by 3e-5. Against CLASS at 0.3 and
     0.06 eV, with and without reionization (`z_re` 6.2 and 9.1), every
     error stayed where it was, EE at l = 2 included. The 2 percent loss of
     EE at l = 2 without the weight, measured before, no longer appears

2. **grids/** - Adaptive k and tau grids, shaped by a fiducial cosmology
   - The grid summary (`tau_star`, `r_s`, `k_D`, ...) reads the opacity and
     the conformal time from one trajectory of `solve_sources`, the kernel
     the spectra use, on a logarithmic grid of the scale factor, so it
     compiles nothing new and integrates nothing beside the solve; that is
     why `grids` imports `sources`
   - `Grids.from_fiducial(fiducial, ...)` builds the `Grids` (wave modes, multipoles,
     fine k grid, save grid) once; passed as `grids=` to
     `cmb_power_spectra` they fix the projection operator across
     batches (else it is rebuilt per batch, 0.3 s). The solve saves at
     `a_save`, the scale factors where the fiducial has the conformal times
     `tau_save` (`scale_factors`), from `A_START` to 1. Every cosmology
     reaches times of its own there, kept as `tau`, and
     `transfer.resample_stencil` (JAX, on the device, differentiable in the
     times) puts its sources on the fiducial's `chi = tau0_ref - tau_save`
     by a 5-point Lagrange stencil through its own points, centred on the
     point nearest each target (`RESAMPLE_STENCIL`; 4 points until
     2026-11-19): the constant shift of before 2026-11-17, generalised.
     The fiducial's targets sit on its own points, where an even stencil
     changes sides and leaves a kink in the times: the two slopes differed
     by 15 percent of `dD_l/domega_b`, `jax.jvp` returned one and a central
     difference their mean, which is the 5-point slope. Derivatives in the
     densities also need a finer k quadrature than the spectra:
     `cmb_power_spectra` with `inputs` defaults to `DERIVATIVE_N_K_FINE` = 6000 fine
     modes. At 1500 the quadrature aliases `j_l(k chi)`, which leaves D_l
     within 1e-3 of CLASS but `dD_l/domega_c` 27 percent of its largest
     value off a CLASS central difference at `l = 1200` (6 to 12 percent
     from `l = 240`); at 6000 it is within 1 percent at every multipole. A
     finite difference of the same pipeline has the same error, so only
     CLASS shows it. With `inputs` it also passes
     `split_derivatives=True`: five columns a thread reserved 9 GB and ran
     the suite out of memory. There is no margin and no
     `ValueError` any more; a conformal age away from the fiducial's costs
     resolution as the shift did (2.7e-4 in D_l at 1 percent, 1e-3 at 2,
     4e-3 at 5). Measured on the 128 batch against the tau solve: 414 ms
     (404), one cosmology 216 ms (225), same gates against CLASS.
     A fresh 128-batch then costs ~1.0 s (thermo 0.3, kernel 0.6)

3. **transfer/** - Line-of-sight integration: `Theta_l(k)`, `E_l(k)` and the lensing potential's
   - Projection as batched matrix products on grids shared by the batch
     (`projection_operator`, `project`): sources shifted in tau onto one
     chi grid by the 5-point `resample_stencil` (each tau0 differs from the reference
     by up to ~100 Mpc), refined in ln k by a precomputed spline matrix, and
     contracted against one weighted table of `j_l`, `j_l'`, `j_l''` on the
     (k, chi) grid. 0.25 ms per cosmology in float32 (default; 2.6e-4 in D_l),
     2.3 ms in float64 (`projection_dtype`). Warm: ~0.29 s at N=1, ~0.7 s at
     N=128 (RTX 4070 SUPER); within 0.25 percent of CLASS at `reio_none` (and
     `reio_camb` at `z_reio`) for
     l = 2..1200, gate 0.5 percent
   - The Bessel table is stored `(n_k_fine, n_ell, 3, n_chi)`, the operand
     layout of the contraction; the old `(n_ell, 3, n_k_fine, n_chi)` made XLA
     transpose gigabytes per call
   - The lensing potential's transfer from the saved Weyl potential (`phi`
     channel) against the lensing kernel (`lensing_transfer`, with the
     cached exact/Limber operators of `lensing_operators`): exact projection
     below `LIMBER_LMIN` = 200, Limber above (needs solved modes to k ~ 1
     Mpc^-1 for l ~ 2500). In `lensing.py` until 2026-11-28
   - `stretched_projection` is `Pipeline`'s: the chi grid stretched per
     cosmology by `chi_star / chi_star_fiducial`, so recombination sits on the
     fiducial's dense points (else TT is 2 percent high at l = 2500 for a 1
     percent shift), the spline in ln k applied by the band of its
     curvature operator (`_numerics.curvature_band`), the Bessel tables in
     chunks of modes, saves and multipoles
   - Rejected after measurement: FFTLog projection (needs 32768 log-chi points
     to resolve recombination and is an order of magnitude more work than the
     table contraction); in-kernel `Theta_l` accumulation (must solve on the
     1500-mode fine k grid, 10 s at N=128); piecewise-in-tau solves; a saved
     history with host-side sources

4. **spectra/** - Unlensed TT, TE, EE and lensing potential `C_l`, and the two pipelines
   - Returns `(ells, cl, dl)` with `cl` and `dl` each a `Spectra` NamedTuple
     (`tt, te, ee`); the E-mode transfer is the quadrupole source `S_j2`
     against a fourth Bessel row `sqrt((l+2)!/(l-2)!) j_l(x)/x^2` (CAMB's
     `sources(2)`), tabulated as `j_l/x^2` directly so it interpolates through
     `x = 0`. EE within 0.35 percent of CLASS and TE within 0.4 percent of
     `sqrt(TT EE)` at l = 2..1200 (gate 2 percent, `tests/test_cmb.py`)
   - Above l ~ 1500 the unlensed TT is 1 to 3 percent off CLASS (the damping
     tail is not gated; `test_power_spectra_match_class` stops at 1200)

   - `lensing_potential_spectrum` takes `P_R` evaluated at the solved modes
     and at the Limber wave numbers, so a caller may pass any primordial
     spectrum (the paper's nested sampling expands in `n_s`)
   - `cmb_power_spectra` (`transfer_functions` then `unlensed_spectra`):
     a batch's unlensed spectra at chosen multipoles, `C_l^{psi psi}` on
     request (`lensing_potential_ells=`), differentiable in `inputs=`
     (merged with `cl_power_spectrum_jax` on 2026-11-28). With `inputs` it
     defaults to float64 projection, 6000 fine modes and split derivatives
   - `Pipeline(fiducial, ...)`: the paper's pipeline, gated against CLASS in
     the paper's `scripts/validation` (every spectrum within 0.5 percent to
     l = 2500). `transfers(ops, cosmologies)` solves with a fixed primordial
     spectrum (`PRIMORDIAL_A_S`), so a program that changes only `A_s` and
     `n_s` reuses it. `spectra_of(ops, transfers, primordial)` applies any
     `primordial(k)` (`Pipeline.power_law`). The operators `ops` are an
     argument, so jitted samplers read the gigabytes of tables in place.
     `cache_dir` keys a pickle of the grids and operators on the sources of
     DISCO-CMB, DISCO-EB and modax
   - `--benchmark-disable` makes `benchmark.pedantic` call its target once
     with no warm-up round, so a test that deals its warm-up batch and its
     checked batch out of one iterator checks the wrong batch; the TT test
     reads `benchmark.disabled` and records the batch it ran
   - `test_power_spectra_derivatives` differences at a relative step of 1e-3
     with a resolvability floor of 1e-5 of `D_l`: a step-acceptance flip
     between the two shifted solves moves `D_l` by ~1e-6 of itself, which at
     the old 1e-5 step was 7e-3 of the derivative's scale once the weights
     sharpened the low-k step control (the JVP is within 3e-4 of a converged
     difference at rtol = atol = 1e-6); the dark-energy density moves EE by
     no more than that noise, so its polarization entries are not compared

5. **lensing/** - Lensed TT, TE, EE, BB
   - `lensed_spectra(tt, te, ee, pp, tables)`: full-sky correlation-function
     method in the form of CAMB's `CorrFuncFullSky` (isotropic deflection to
     all orders, anisotropic to second order in `C_gl,2`), returning lensed
     TT, TE, EE and BB; twelve Wigner d-tables from `lensing_tables(lmax)`
     built once (~600 MB at l = 3000 in float32); sums over every l, so
     `every_ell` splines the sampled spectra
   - Gates (`tests/test_lensing.py`): the convolution alone reproduces CLASS's
     lensed TT and EE from CLASS's inputs to 5e-4, TE to 3e-4 of
     `sqrt(TT EE)`, BB to 1 percent; `C_l^{psi psi}` within 1 percent of
     CLASS to l = 1000; end to end, lensed TT within 5e-3 and EE/TE within
     2 percent of CLASS to l = 1500. CLASS references need
     `perturbations_sampling_stepsize = 0.01`: at the default 0.1 CLASS's own
     `C_2^{pp}` is 1.2 percent low
   - A Bessel table of ~150 multipoles to l = 3000 does not fit a 12 GB device;
     sample the acoustic peaks every 40 (as CLASS does)

6. **_numerics.py** - `array_cache`, `trapezoid_weights` and `Spline`, the
   natural cubic spline on any grid, batched over `y`'s columns
   (`Spline(x, y).evaluate(x_new)`): the transfer refinement in ln k, the
   Limber weights and `every_ell` (moved from DISCO-EB on 2026-11-12).
   `curvature_band` and `banded` apply its second-derivative operator as a
   band
