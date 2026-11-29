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

:::{grid-item-card} Computing derivatives
:link: usage/derivatives
:link-type: doc

`jax.jacfwd` of the spectra in any cosmological parameter.
:::

:::{grid-item-card} Lensing the spectra
:link: usage/spectra
:link-type: doc

The lensing potential, and the lensed TT, TE, EE and BB.
:::

:::{grid-item-card} Examples
:link: examples/batched_cmb_power_spectra
:link-type: doc

Notebooks, from a batch of spectra to a comparison with CLASS.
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
