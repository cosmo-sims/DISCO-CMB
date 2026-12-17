# Quickstart

```{include} ../README.md
:start-after: <!-- start:overview -->
:end-before: <!-- end:overview -->
```

## Installation

```{include} ../README.md
:start-after: <!-- start:install -->
:end-before: <!-- end:install -->
```

## Your first spectra

```{include} ../README.md
:start-after: <!-- start:quickstart -->
:end-before: <!-- end:quickstart -->
```

`cl` and `dl` are `Spectra` with the `tt`, `te`, `ee` and lensing potential
`pp` spectra, each of shape `(n_cosmologies, lmax + 1)` from $\ell = 0$.
`cl` is dimensionless and `dl` is $\ell(\ell+1)C_\ell/2\pi$ in
$\mu\mathrm{K}^2$. `lensed_spectra(cl, grid)` lenses them.

## Where to go next?

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Computing a batch of spectra
:link: usage/spectra
:link-type: doc

The three steps, `solve_cmb` and the grid.
:::

:::{grid-item-card} Comparison with CLASS
:link: examples/comparison_with_class
:link-type: doc

The unlensed, lensed and lensing potential spectra against CLASS.
:::

::::

```{toctree}
:hidden:

Quickstart <self>
motivations
design
development
acknowledgement
```

```{toctree}
:hidden:
:caption: Usage

usage/spectra
usage/derivatives
```

```{toctree}
:hidden:
:caption: Examples

examples/batched_cmb_power_spectra
examples/comparison_with_class
examples/planck_2018_inference
examples/planck_2018_extensions
examples/neutrino_mass_profile
examples/light_relics_forecast
examples/self_dragged_dark_radiation
```

```{toctree}
:hidden:
:caption: API Reference

api/sources
api/grids
api/transfer
api/spectra
api/lensing
```
