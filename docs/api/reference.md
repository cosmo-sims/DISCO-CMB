# API reference

The public API is the six names `discocmb` exports:
`cmb_power_spectra` and `Grids` for the unlensed spectra of a batch,
`lensed_spectra` and `lensing_tables` to lens them, and `Pipeline` for
the unlensed, lensed and lensing potential spectra of an inference loop.

```{eval-rst}
.. automodule:: discocmb
```

## The stages

Each stage of the pipeline is a subpackage, which exports its building
blocks. The sections below leave out the public names documented above.

```{eval-rst}
.. automodule:: discocmb.grids
   :exclude-members: Grids
```

```{eval-rst}
.. automodule:: discocmb.sources
```

```{eval-rst}
.. automodule:: discocmb.transfer
```

```{eval-rst}
.. automodule:: discocmb.spectra
   :exclude-members: Pipeline, Spectra, cmb_power_spectra
```

```{eval-rst}
.. automodule:: discocmb.lensing
   :exclude-members: lensed_spectra, lensing_tables
```
