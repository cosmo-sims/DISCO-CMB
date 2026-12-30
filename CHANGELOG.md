# Changelog

Releases are cut by python-semantic-release from the Conventional Commits on
`main`; each entry below is generated, so edit commit messages, not this file.

<!-- version list -->

## v1.1.2 (2026-12-30)

### Bug Fixes

- **deps**: Require disco-eb 2.8.1 for numzyme
  ([`90a70a8`](https://github.com/cosmo-sims/DISCO-CMB/commit/90a70a8f22c397bd619a2e7ed840b882110045bb))


## v1.1.1 (2026-12-29)

### Bug Fixes

- Gather without a keyword JAX 0.6.2 lacks
  ([`074f2ba`](https://github.com/cosmo-sims/DISCO-CMB/commit/074f2baa9aee62b80dd33d8cffc3a6f15c131f11))

### Testing

- Compare C_l^pp with an exact CLASS
  ([`69be799`](https://github.com/cosmo-sims/DISCO-CMB/commit/69be7992fba1b1bdb8a29b77f6e60c0fa7550cdb))

- Widen the chunked projection's bound
  ([`d454bfa`](https://github.com/cosmo-sims/DISCO-CMB/commit/d454bfae485e6b8aae65665f7f10e726f49c3681))


## v1.1.0 (2026-12-26)

### Build System

- **deps**: Require disco-eb 2.7.0
  ([`18241d5`](https://github.com/cosmo-sims/DISCO-CMB/commit/18241d543e2c6a22583d181ef5e3d613fe75729a))

### Documentation

- Say how the package reaches AMD GPUs
  ([`50d2868`](https://github.com/cosmo-sims/DISCO-CMB/commit/50d2868b9ddcb119310b3a2932850441942f29dc))

### Features

- Add cpu and hip extras
  ([`7bc5d03`](https://github.com/cosmo-sims/DISCO-CMB/commit/7bc5d03417e8b93984380a67bf035daadd3a12a8))

- Run the kernel tests on modax's CPU target
  ([`e0839b3`](https://github.com/cosmo-sims/DISCO-CMB/commit/e0839b3a364ce18c2d1ae91b74a9420864d78a87))


## v1.0.0 (2026-12-22)

### Features

- Declare the public API stable
  ([`aad4824`](https://github.com/cosmo-sims/DISCO-CMB/commit/aad4824e2f5b63a1d9661ebc68ce430b19f2009d))

### Breaking Changes

- The nine names that discocmb exports are now the stable API, and changes to them follow semantic
  versioning.


## v0.3.0 (2026-12-22)

### Bug Fixes

- Weigh named neutrino species' bins as psi
  ([`0216cf5`](https://github.com/cosmo-sims/DISCO-CMB/commit/0216cf576d2a82021c1a9d868ebcad2522eae97b))

- **deps**: Raise modax and numba-enzyme floors
  ([`c73240f`](https://github.com/cosmo-sims/DISCO-CMB/commit/c73240fc3dcd81bdd6ada7cc4a09856e9024d93d))

- **sources**: Write 1/k^2 as the square of 1/k
  ([`8eaaec0`](https://github.com/cosmo-sims/DISCO-CMB/commit/8eaaec09c22e8ce1dd950bea6ca7021bed212302))

### Build System

- **deps**: Lock modax-solvers 0.8.0
  ([`feba87e`](https://github.com/cosmo-sims/DISCO-CMB/commit/feba87ea0f326d8a1e35763339855c51038c244c))

- **deps**: Require disco-eb>=2.6.0
  ([`c32b9ce`](https://github.com/cosmo-sims/DISCO-CMB/commit/c32b9ce49a35eb80e84a3138e63ceac5e56476df))

- **deps**: Require disco-eb>=2.6.1
  ([`64ed0b2`](https://github.com/cosmo-sims/DISCO-CMB/commit/64ed0b25aae892006586d95f7557d4c5460a7aad))

### Documentation

- **examples**: Add dragged dark radiation
  ([`a221c74`](https://github.com/cosmo-sims/DISCO-CMB/commit/a221c747a8c01e5aec5e884abdbdce1e64a1a6dd))

- **examples**: Add the paper's three applications
  ([`74a0a4d`](https://github.com/cosmo-sims/DISCO-CMB/commit/74a0a4d847c92c8cf1cbf0f7b25a006b2e2013a5))

- **examples**: Define the applications' likelihoods
  ([`b8af182`](https://github.com/cosmo-sims/DISCO-CMB/commit/b8af1822fb58b22c2cc4cb876ed8c788ec48af60))

- **examples**: Expand the Planck notebook's intro
  ([`18624e2`](https://github.com/cosmo-sims/DISCO-CMB/commit/18624e2209e352a63e80ba6699f90d01ccaed360))

- **examples**: Profile the neutrino mass from zero
  ([`d0d63b1`](https://github.com/cosmo-sims/DISCO-CMB/commit/d0d63b1f05ca8d837c361c190c5a3f7db82265d7))

- **examples**: Rewrite applications from paper
  ([`07784d7`](https://github.com/cosmo-sims/DISCO-CMB/commit/07784d7fde4f0b5768c36999b1bf864d7f421f99))

- **examples**: Vary three equal neutrino masses
  ([`6431835`](https://github.com/cosmo-sims/DISCO-CMB/commit/643183579f6368660923cfba455040620801ef4e))

### Features

- **transfer**: Project a batch in chunks
  ([`1eeafa7`](https://github.com/cosmo-sims/DISCO-CMB/commit/1eeafa78449229dbbf9340fc539b8d7c805a29ba))

### Performance Improvements

- Compile solve_cmb as one program
  ([`02c5933`](https://github.com/cosmo-sims/DISCO-CMB/commit/02c5933460a0ed895e77494d952d9667fce222c5))

### Testing

- Drop N_mnu from the reference cosmology
  ([`fcf25e7`](https://github.com/cosmo-sims/DISCO-CMB/commit/fcf25e713426aa070d0d4bd0be247e4ef3483421))


## v0.2.1 (2026-11-29)

### Documentation

- Point the shared cosmologies at helpers.py
  ([`5086e8a`](https://github.com/cosmo-sims/DISCO-CMB/commit/5086e8a0d951ba2a1dc4629c21ebaffb7e686915))

### Performance Improvements

- Band the Limber weights
  ([`476de05`](https://github.com/cosmo-sims/DISCO-CMB/commit/476de0528f8e43cec9950cb15723b9a6f89439c7))

- Form the visibility once per cosmology
  ([`5199688`](https://github.com/cosmo-sims/DISCO-CMB/commit/519968879dd865bd214f686f0fff6d2e63dacc09))

- Gather the chi stencil in the sources' type
  ([`dcabf11`](https://github.com/cosmo-sims/DISCO-CMB/commit/dcabf11ffc58d079cef785b129a63bb4ecd2abf6))

- Spline and tilt in the grid's precision
  ([`c110eb4`](https://github.com/cosmo-sims/DISCO-CMB/commit/c110eb41730bd4328c417de9b6d444bd794aaeb8))

### Refactoring

- Drop the spline's NaN fill, tables.lmax
  ([`ef2bd83`](https://github.com/cosmo-sims/DISCO-CMB/commit/ef2bd8314d425351eb8bc1cf6f211160a00fd85d))

### Testing

- Count DISCO-EB's graph kernels
  ([`09980e6`](https://github.com/cosmo-sims/DISCO-CMB/commit/09980e68326eabdbe01ad3d0c66c976203befe63))


## v0.2.0 (2026-11-29)

### Bug Fixes

- Correct the CMB derivatives in the densities
  ([`5190ccb`](https://github.com/cosmo-sims/DISCO-CMB/commit/5190ccb828801e14e761441af4b55173f55dd767))

### Build System

- Lock modax-solvers 0.7.0
  ([`68bce7d`](https://github.com/cosmo-sims/DISCO-CMB/commit/68bce7d6e71974ab0c26a46f1e7520a146643382))

- Take disco-eb 2.2.0 from PyPI
  ([`496d199`](https://github.com/cosmo-sims/DISCO-CMB/commit/496d19965f0a043fab798d95a05017c914fe8fae))

- Use disco-eb 2.1.0 from the sibling repo
  ([`4eefdd3`](https://github.com/cosmo-sims/DISCO-CMB/commit/4eefdd3f65ec8ee8c6d978dbfe01b22322f0e544))

### Continuous Integration

- Release from the upstream repository only
  ([`e200857`](https://github.com/cosmo-sims/DISCO-CMB/commit/e20085779288d6730b0e7094e8d2048cad2edc94))

### Documentation

- Add design, usage and example notebooks
  ([`2fb153e`](https://github.com/cosmo-sims/DISCO-CMB/commit/2fb153eb2b9e4df25fbaec08f60ec0d296fb7299))

- Add the DISCO-CMB logo
  ([`e8c0426`](https://github.com/cosmo-sims/DISCO-CMB/commit/e8c0426d22026e0aade8bbe5b04aeb29e65b2951))

- Differentiate in derived parameters
  ([`8d66313`](https://github.com/cosmo-sims/DISCO-CMB/commit/8d66313426c884fc70b4065c6079513d21d0102f))

- Document the returned named tuples
  ([`dfba51f`](https://github.com/cosmo-sims/DISCO-CMB/commit/dfba51f714e6b53a5af051a820ad956c25ee819f))

- Keep two cards on the quickstart page
  ([`ad35133`](https://github.com/cosmo-sims/DISCO-CMB/commit/ad35133360e8cac5b0d7ec9da33deb2e7c2df58a))

- Reword the stage overviews and notebooks
  ([`be484aa`](https://github.com/cosmo-sims/DISCO-CMB/commit/be484aac689dd395ae78fc47ec42a6f76a319acf))

- Rewrite docstrings and comments plainly
  ([`b8ca9b0`](https://github.com/cosmo-sims/DISCO-CMB/commit/b8ca9b0222f9e63015fa11a2aa5e86306834f63e))

- Tighten the docs pages and test docstrings
  ([`a6317c8`](https://github.com/cosmo-sims/DISCO-CMB/commit/a6317c80e773df6c9106be850309e19b2aa658ae))

- Widen the README logo to match DISCO-EB
  ([`41a8a5c`](https://github.com/cosmo-sims/DISCO-CMB/commit/41a8a5cb18878dd313e680880be64043e117348c))

### Features

- Project sources saved at scale factors
  ([`4be53e0`](https://github.com/cosmo-sims/DISCO-CMB/commit/4be53e034d99e1dd964be2bd43b5c00c7aad8357))

### Performance Improvements

- Drop massive neutrinos from step control
  ([`9007eb6`](https://github.com/cosmo-sims/DISCO-CMB/commit/9007eb6c285226a4822ed0e48a3e9a309ec61b81))

- **lensing**: Transform the correction only
  ([`62a5f35`](https://github.com/cosmo-sims/DISCO-CMB/commit/62a5f35d1f853ec351ec0f9136d68d9e97880128))

### Refactoring

- Export only the documented API
  ([`8bc7343`](https://github.com/cosmo-sims/DISCO-CMB/commit/8bc7343b4360a86c822aeab496b26525bb9fbdcd))

- Follow DISCO-EB's plain convention
  ([`9002338`](https://github.com/cosmo-sims/DISCO-CMB/commit/90023388a59bda34c340a820f8a94fa141d509f5))

- Own the cubic spline
  ([`ea7b623`](https://github.com/cosmo-sims/DISCO-CMB/commit/ea7b6239c79e59dc3567a14b7aca668ed28420a5))

- Pass DISCO-EB's inputs by name
  ([`647ad5e`](https://github.com/cosmo-sims/DISCO-CMB/commit/647ad5e620c6763180a9d85b19cf8ad21a5e38e7))

- Split discocmb into pipeline stages
  ([`ae3bf96`](https://github.com/cosmo-sims/DISCO-CMB/commit/ae3bf96a98180bbec2a4d77cd48dd38b6823151b))

- Split the pipeline into steps on a Grid
  ([`d40f3ee`](https://github.com/cosmo-sims/DISCO-CMB/commit/d40f3ee8125a9936527c657e61b642c6c66ba017))

- Take DISCO-EB cosmologies of a model
  ([`e235d2f`](https://github.com/cosmo-sims/DISCO-CMB/commit/e235d2fb32ed6711169c009202c0156e00a6b079))

### Testing

- Follow modax's single-precision kernel
  ([`0bdcd82`](https://github.com/cosmo-sims/DISCO-CMB/commit/0bdcd82bffc56474ee13288fa6023bf6e5bfd7c9))

- Give reionization by z_re
  ([`e3dedc7`](https://github.com/cosmo-sims/DISCO-CMB/commit/e3dedc71db33b4779fb05b8a38c671042e6fc8aa))


## v0.1.0 (2026-11-11)

- Initial Release
