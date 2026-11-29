# Motivations

The CMB spectra follow from the Einstein-Boltzmann solve in two more steps.
The line-of-sight integral projects the sources $S(k, \tau)$ onto each
multipole,

$$
\Theta_\ell(k) = \int_0^{\tau_0} \mathrm{d}\tau \, S(k, \tau) \, j_\ell\big(k(\tau_0 - \tau)\big),
$$

and an integral over $k$ against the primordial curvature spectrum
$P_\mathcal{R}(k)$ gives the angular power spectrum,

$$
C_\ell^{XY} = 4\pi \int \mathrm{d}\ln k \, P_\mathcal{R}(k) \, X_\ell(k) \, Y_\ell(k),
$$

where $X$ and $Y$ stand for the temperature $\Theta_\ell$ or the E-mode
polarization $E_\ell$. DISCO-CMB builds upon the results of the Einstein-Boltzmann solve in [DISCO-EB](https://cosmo-sims.github.io/DISCO-EB).

## Why run it on a GPU?

The line-of-sight integral consists of lots of multiplication-accumulation operations with no branches and no adaptive
steps. $j_\ell(k\chi)$ depends only on the multipole, the wave number and the
distance, so once a batch shares grid of $k$ and $\chi$ one table of Bessel functions can be pre-computed and the projection becomes a large matrix product over a batch of cosmologies, identical and independent work that is ideal for a GPU. Lensing is again a contraction against fixed tables, since the Wigner $d$-functions of the
correlation-function method depend only on $\ell_\mathrm{max}$ and the
angles.
