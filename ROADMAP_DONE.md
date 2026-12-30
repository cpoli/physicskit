# Roadmap: done

Finished items from [ROADMAP.md](ROADMAP.md), grouped by the release they
shipped in, as in CHANGELOG.md. Each keeps its old number ("formerly item
N") because other notes cite it. Open work stays in `ROADMAP.md`.


### Unreleased

**The epsilon expansion in `statphys`** (first bullet of item 27,
Kardar, *Statistical Physics of Fields*, chapter 5). New
`statphys/chapters/epsilon_expansion.py`: `lgw_beta_functions` (Kardar's
one-loop recursions, eq. 5.38, with `K = Lambda = 1`),
`lgw_angular_factor` (`K_d = S_d / (2 pi)^d`), `gaussian_fixed_point`,
`wilson_fisher_fixed_point` (the exact zero of the one-loop equations, or
its O(epsilon) truncation), `lgw_scaling_eigenvalues`,
`epsilon_expansion_exponents` (nu, eta, gamma, alpha, beta, delta to
O(epsilon)), `lgw_flow` and `lgw_critical_t` (bisection onto the
critical surface). Checks: the linearized `1/y_t` equals
`1/2 + (n + 2) epsilon / (4 (n + 8))` to O(epsilon^2) for n = 1, 2, 3
and 10, `y_u = -epsilon`, `eta = 0`, the Gaussian eigenvalues are
`(2, epsilon)`, the exponents obey the scaling relations to O(epsilon),
and in d = 3 the critical trajectory from `u0 = 1e-3` passes within 0.1%
of the Wilson-Fisher point. In d = 4, `u` decays as `1 / l`. History:
1972, Wilson and Fisher, with its own example in
`examples/statphys/renormalization/`. The Wilson-Fisher citation was
checked online. The Kardar equation numbers were not checked against a
copy of the book.

**Gamma decay in `nuclear`** (first bullet of item 29, Krane chapter
10). New `nuclear/gamma.py`: `weisskopf_rate(multipolarity, E, A)` from
the general single-proton formula, `internal_conversion_coefficient`
(Krane's unscreened, non-relativistic K-shell estimate, chosen over a
lookup table), `gamma_recoil_energy` and `mossbauer_fraction` (the
Lamb-Mössbauer factor of a Debye solid). Checks: the formula reproduces
all eight coefficients of Krane's Weisskopf table to 7%, including the
`[check]`ed E1 value `1.0e14 A^(2/3) E^3` (1.03e14) and M1 `5.6e13 E^3`.
The ratio of successive multipoles equals a closed-form pure number times
`(kR)^2`. The recoil-free fraction is `exp(-3 E_R / 2 k Theta_D)` at 0 K,
falls monotonically, and its exponent tends to the classical
`6 E_R T / k Theta_D^2` with the `Theta_D / 36 T` correction. 57Fe gives
f = 0.82 at 300 K. The conversion estimate falls below the tabulated
Dirac-Fock values for heavy atoms (5e-3 against BrIcc's 0.0915 for the
661.7 keV M4 line of 137Ba), and the docstring says so. History: 1951
Weisskopf, 1958 Mössbauer, each with its own example in
`examples/nuclear/radioactivity/`. The Krane coefficients were checked by
derivation, not against a copy of the book, and the IC formula is cited
to chapter 10 without an equation number.

**Textbook coverage maps** (formerly item 9). New docs section
`docs/source/coverage/`, one page per domain, with a hub card in the
docs index. Each page lists the chapters of the domain's textbook and
marks each one covered, partly covered, missing (citing the ROADMAP item
that fills it) or covered by a sibling kit (naming the module). Kardar
is used for `statphys` and Brack and Bhaduri for `semiclassical`. The
tables of contents of Chen, Carroll and Ostlie, Krane, Griffiths's
*Elementary Particles*, Acheson, Carroll's *Spacetime and Geometry*,
Livan, Novaes and Vivo, Kardar and Brack and Bhaduri were read online.
Chapters that were missing and had no item became items 25 to 29. No
new physics code.

**Polarization in `optics`** (item 13, Hecht chapters 4 and 8). New
`optics/polarization.py`: Jones vectors (`jones_vector`), the matrices
`linear_polarizer`, `wave_plate` and `rotator`, `stokes_parameters`,
`stokes_vector`, `degree_of_polarization`, `mueller_matrix` for partly
polarized light, and the closed forms `fresnel_coefficients`,
`brewster_angle` and `critical_angle`. `fresnel_coefficients` uses the
`r_p = r_s` at normal incidence sign convention of `multilayer_response`
and matches it with no layers to 1e-12, including absorbing media and
total internal reflection. Doing so found that `multilayer_response` gave
the conjugate reflection phase under total internal reflection, now
fixed. Checks: `I = I0 cos^2(theta)`, 1/8 of unpolarized light through
polarizers at 0, 45 and 90 degrees, `S3 = 1` up to sign after a
quarter-wave plate at 45 degrees, a half-wave plate rotating linear light
by `2 theta`, and for `n = 1.5` glass `R = 0.04`, `R_p = 0` at 56.31
degrees and total reflection beyond 41.81 degrees. History: 1809 Malus,
1815-1823 Brewster and Fresnel, 1852 Stokes and 1941 Jones, each with its
own example in `examples/optics/polarization/`. The Malus and Fresnel
citations were checked online for volume and first page only.

**Stellar lifetimes in `astro`** (first bullet of item 28, Carroll and
Ostlie chapter 13). In `astro/stellar_structure.py`:
`main_sequence_lifetime` (`0.1 * 0.007 M c^2 / L(M)` with
`main_sequence_luminosity`), `isothermal_core_pressure` and
`isothermal_core_max_pressure` (Emden's isothermal equation) and
`schonberg_chandrasekhar_limit` (`0.37 (mu_env / mu_core)^2`, Carroll and
Ostlie eq. 13.1). New `constants.SOLAR_LUMINOSITY_W` (IAU 2015 nominal).
Checks: the Sun lives 10.4 Gyr, the lifetime goes as `M^(-2.5)`, the
isothermal sphere's pressure ceiling is `1.398 c_s^8 / (G^3 M^2)` at
`xi_0 = 6.451` (the Bonnor-Ebert value), and a helium core under a solar
envelope is limited to 8% of the mass. The 0.37 coefficient is quoted,
not derived; the ceiling reproduces its `(mu_env / mu_core)^2` scaling.
History: 1942 Schönberg and Chandrasekhar.

**Collisions, resistivity and diffusion in `plasma`** (first bullet of
item 16, Chen chapter 5). New `plasma/collisions.py`: `coulomb_logarithm`
(NRL forms), `electron_ion_collision_frequency` (Braginskii,
matching the NRL `2.91e-6 n lnΛ T^(-3/2)`), `spitzer_resistivity`
(Chen's `5.2e-5 Z lnΛ / T^(3/2)` ohm m, within 2% of
`0.51 m_e nu_ei / (n e^2)`), `ambipolar_diffusion_coefficient`,
`classical_cross_field_diffusion` (`eta_perp n k(Te+Ti) / B^2`,
`eta_perp = 2 eta_par`), `bohm_diffusion` and the Crank-Nicolson
`simulate_ambipolar_slab_decay`. Checks: 100 eV hydrogen with lnΛ = 10
gives 5.2e-7 ohm m, `D_a = 2 D_i` at equal temperatures, and the slab's
lowest mode decays in `(L/pi)^2 / D_a` to 0.1%. History: 1949 Bohm
(with Burhop and Massey), 1953 Spitzer and Härm.

**`nuclear` domain split from `particle`** (Krane, *Introductory Nuclear
Physics*). New `physicskit/nuclear/` with `radioactivity`, `alpha_decay`,
`structure`, `scattering` and `visualizers` (moved from `particle`, which
keeps shims re-exporting the old names), plus `stopping` (Bethe formula,
CSDA range and Bragg curve, within 1% of NIST PSTAR for protons in water
at 10-200 MeV), `forces` (Yukawa), `deuteron` (square-well Bethe-Peierls),
`reactions` (Breit-Wigner) and `fission` (Bohr-Wheeler). The (1-x)^3 and
(1-x)^4 barrier coefficients were written from memory and are marked
`[check]`. Ten history entries and their examples moved from `particle`
to `docs/source/history/nuclear_breakthroughs.rst`. New history: 1930
Bethe, 1935 Yukawa, 1935 Bethe and Peierls, 1936 Breit and Wigner, 1939
Bohr and Wheeler.

**Special relativity in `relativity`** (formerly item 12).
`relativity/chapters/special.py` (`c = 1`) has `lorentz_transform` (on
`particle.kinematics.boost`), `velocity_addition`,
`relativistic_doppler`, `aberration_angle`, `proper_time`,
`rindler_worldline`, `spacetime_interval`, time dilation, length
contraction and the Michelson-Morley fringe shift, and
`visualizers/spacetime_diagrams.py` has `plot_minkowski_diagram`.
History: 1887 Michelson and Morley, 1905 Einstein, 1908 Minkowski.

**Electromagnetism between statics and FDTD in `fields`** (formerly item
14). `fields/induction.py` has Neumann's `mutual_inductance` (matching
Maxwell's coaxial-loop formula to 2e-5), `coaxial_loops_mutual_inductance`,
`motional_emf` and `rl_transient`. `fields/radiation.py` has
`lienard_wiechert_fields` (retarded time by root finding),
`larmor_power`, `lienard_power`, `linear_acceleration_pattern` and
`peak_emission_angle`. `fields/matter.py` has `solve_poisson_dielectric`,
`bound_charge_density` and `magnetized_body_field`. The Mossotti and
Clausius citations were written from memory and are not yet checked.
History: 1831 Faraday (with Neumann 1845), 1837 Faraday's dielectrics
(with Mossotti 1850 and Clausius 1879), 1897 Larmor, 1898 to 1900
Liénard and Wiechert.

**The middle chapters of solid-state physics in `condensed`** (formerly
item 15). `semiconductors.py` (carrier densities, the p-n junction in the
depletion approximation and from Poisson's equation, Shockley's law),
`magnetism.py` (Brillouin, Curie, Pauli, Landau, Langevin, the Weiss mean
field, magnons and Bloch's `T^(3/2)` law), the Kronig-Penney comb and the
central equation in `models.py`, and `josephson.py` (RCSJ I-V curves,
Shapiro steps, the SQUID) on `DrivenPendulum` with a new `torque`. History:
1905 Langevin, 1907 Weiss, 1930 Bloch, 1931 Kronig and Penney, 1931
Wilson, 1949 Shockley, 1962 Josephson.

**Hadrons and nuclei in `particle`** (formerly item 17).
`particle/quark_model.py` has the SU(3) weight diagrams of the baryon
octet, decuplet and meson nonet, `gell_mann_okubo` (within 1% of the
measured Lambda), `decuplet_equal_spacing` (the Omega-minus within 1% of
1672.45 MeV) and `baryon_magnetic_moment` (`mu_n / mu_p = -2/3`).
`particle/nuclear.py` adds `shell_model_levels` (oscillator or
Woods-Saxon with spin-orbit, on `NumerovSolver`, with the proton's
symmetry and Coulomb terms), `shell_closures`, `last_nucleon_spin_parity`
(5/2+ for oxygen-17, 9/2+ for lead-209, 9/2- for bismuth-209),
`gamow_factor`, `alpha_half_life` (uranium-238 and polonium-212 within a
factor of 100) and `geiger_nuttall_fit`; the Cockcroft-Walton example now
calls `gamow_factor`. The alpha Q values and PDG masses were written from
memory and are not yet checked against the primary tables. History: 1911
Geiger and Nuttall, 1949 Goeppert Mayer and Haxel, Jensen and Suess, 1961
Gell-Mann and Ne'eman, 1964 quarks and the Omega-minus.

**Two sections of Griffiths in `quantum`** (formerly item 20).
`quantum/chapters/angular_momentum.py` has `clebsch_gordan` from Racah's
formula, `couple_spins` and `hyperfine_splitting_hydrogen` (5.88e-6 eV,
1421 MHz to first order, 21.1 cm). `quantum/chapters/adiabatic.py` has
`landau_zener_probability`, the integrated `landau_zener_sweep`,
`berry_phase` and `spin_coherent_state`. History: 1931 Wigner, 1951 Ewen
and Purcell, 1932 Landau and Zener, 1984 Berry.

**Two first-course chapters in `classical`** (formerly item 21).
`DrivenDampedOscillator` with its resonance curve, phase lag, quality
factor and transient, and `classical/systems/variational.py` with the
brachistochrone, `descent_time` and a minimizer that converges to the
cycloid. History: 1739 Euler, 1696 Johann Bernoulli.

**Surface waves and Taylor-Couette flow in `fluids`** (formerly item 22).
`fluids/systems/water_waves.py` (capillary-gravity dispersion, phase and
group velocity, packet spreading, the 19.47 degree Kelvin wake) and
`circular_couette_velocity`, `rayleigh_criterion` and the narrow-gap
Taylor-Couette onset in `instabilities.py`. History: 1841 Airy, 1887
Kelvin, 1923 Taylor.

**Quasiperiodicity and synchronized chaos in `chaos`** (formerly item
23). `CircleMap`, `winding_number` and `mode_locking_interval` with the
Arnold tongues and the devil's staircase; `PecoraCarrollLorenz` with its
conditional Lyapunov exponents and `ogy_control` for the Hénon map.
History: 1961 Arnold, 1983 Jensen, Bak and Bohr, 1990 Pecora and
Carroll, 1990 Ott, Grebogi and Yorke.

**The spectral form factor in `rmt`** (formerly item 24).
`rmt/stats/form_factor.py` has `spectral_form_factor` (with the connected
part, over one or many unfolded spectra) and
`spectral_form_factor_theory` (Poisson, GOE, GUE, GSE). History: 1985
Berry, linked from the Gutzwiller entry of `semiclassical`; the example
shows the ramp and plateau for the Gaussian ensembles and for SYK.

**Remaining single-section topics** (formerly item 11). Four leftovers
from earlier items, each with its own history entry and example.
`semiclassical/core/classical_s_matrix.py`: Miller's classical S-matrix
(1970). `semiclassical/systems/dynamical_tunnelling.py`: Davis and
Heller's dynamical tunnelling (1981), with the Mathieu instability of the
symmetric stretch and the doublet 37/38 split by 0.0209.
`statphys/chapters/lieb_liniger.py`: the Lieb-Liniger Bose gas (1963),
solving the Lieb equation for `e(gamma)` (`e(1) = 0.63915`), checked
against the Bogoliubov and strong-coupling series, the finite-N Bethe
equations and the Tonks-Girardeau limit `pi^2/3`.
`astro/gravitational_collapse.py`: the free-fall time, the homologous
cycloid collapse and the Larson-Penston similarity solution (1969),
whose `alpha(0) = 1.6658`, `A = 8.854` and `v = -3.278` match Hunter
(1977). Larson, Penston, Hunter and Lieb-Liniger citations were checked
online.

### 0.4.1

**A release workflow that publishes** (formerly item 2). The `v0.4.1` tag
push ran `release.yml` end to end with no manual step: it published the
wheel and sdist to PyPI through the trusted publisher (environment
`pypi`), created the GitHub Release, which Zenodo archived as
`10.5281/zenodo.23909506`, and rebuilt `gh-pages`. The GitHub Release
and `gh-pages` jobs need only the build, so a PyPI failure no longer
skips them. The manual TestPyPI dry run still fails with
`invalid-publisher` (four runs on 2026-11-02): TestPyPI has no trusted
publisher for `cpoli/physicskit`, `release.yml`, environment `testpypi`.
Add one there (a pending publisher if the project does not exist yet) to
use the dry run before a release.

**0.4.1 released** (formerly item 3, except conda-forge, now item 3).
The CHANGELOG records the CI move, the docs metadata, the README changes
and the faster tests alongside the fixes and workflows below.

**The gallery runs in CI again** (formerly item 1). The `Docs` workflow
is enabled. The nightly runs of 2026-10-27 to 2026-10-29 failed because
they built `349e9fec`: the commit that installs ffmpeg for the animation
examples was not pushed until 2026-10-30, and every run since has passed.
The PR path then failed in "Select examples to execute", because
`git diff origin/main...HEAD` found no `origin/main` ref in the checkout.
It now diffs the merge commit against its first parent. A test PR that
broke one example's `Check` (#1, closed) executed only that example, took
the rest from the cached gallery, and failed on the `AssertionError` in
3 minutes. The full build on `main` passes and redeploys `gh-pages`.

**A correct `Percolation2D.fractal_dimension`** (formerly item 3). It
returned `log M / log R_g` for a single cluster, up to 2.26 at `L = 128`.
It now fits the slope of `log M(R)` against `log R` for the spanning
cluster at `p_c` (the sandbox method), averaged over the `n_trials`
realizations that span, and gives 1.88 at `L = 256` against the exact
`91/48 ≈ 1.896`. The signature is unchanged. The percolation example's
`Check` asserts it, and the CHANGELOG records the fix.

**A correct `weibel_growth_rate`** (formerly item 4). It returned
`gamma^2 = omega_pe^2 (A - 1) - k^2 c^2`, which peaks at `k = 0`. It now
returns the small-growth kinetic limit for a bi-Maxwellian (Davidson
1983), `gamma = sqrt(2/pi) k v_th_par / A * (A - 1 - k^2 c^2 / omega_pe^2)`,
which is zero at `k = 0`, peaks at `k c / omega_pe = sqrt((A - 1) / 3)`
and keeps the old cutoff. It takes a new required `v_th_par`.
`simulate_weibel_filamentation` used the SI speed of light on a grid of a
few units, so no filaments formed; it now takes `c` and `v_th_par`. The
example's `Check` asserts the zero, the peak, the cutoff, and the
measured growth rate of the dominant mode against the function.

**CI off deprecated runners and actions** (formerly item 8). All four
workflows use the Node 24 majors of `checkout`, `setup-python`,
`upload-artifact`/`download-artifact` and `codecov-action`. `ci.yml` and
`benchmarks.yml` have `concurrency` groups that cancel superseded runs,
and pytest runs with `--dist worksteal`, so CI takes about 13 minutes
instead of 28. `ubuntu-latest` stays unpinned: a run on Ubuntu 26.04
(branch `ci/ubuntu-26-check`, 2026-10-21) passed with no annotations.

### 0.4.0

**A DOI for each release** (formerly item 1). The repository is enabled
on Zenodo. The 0.4.0 GitHub Release has its own version DOI,
`10.5281/zenodo.23116492`, which is in `CITATION.cff` and on a README
badge. 0.2.0 and 0.3.0 had no GitHub Release and have no DOI.


**A blocking type check** (formerly item 2). `mypy` checks the whole
package with `check_untyped_defs`, `strict_equality` and
`warn_unreachable` on for all library code, and CI fails on any error;
the advisory job is gone. Tests are checked at the signature level only.
The 165 errors this turned up in library code were mostly `None`
defaults without `Optional`, njit callback slots typed as `None`, and
lists passed where an `ndarray` was annotated. CLAUDE.md now gives the CI
Python range as 3.10-3.14.

**Automated releases and docs deployment** (formerly part of item 1).
Pushing a `vX.Y.Z` tag runs `.github/workflows/release.yml`: it checks the
tag against `physicskit.__version__` and the `CITATION.cff` version,
builds the wheel and sdist, publishes to PyPI with trusted publishing,
creates the GitHub Release from the CHANGELOG section and rebuilds
`gh-pages`. The steps are in CONTRIBUTING.md under "Releasing". The
PyPI step has not yet succeeded, and the docs workflow was later disabled
(see items 1 and 2).

**One gallery convention for `rmt`** (formerly item 1). The 20 `rmt`
examples are now `plot_*.py` scripts titled after their breakthroughs, in
five sections (`gaussian_ensembles`, `spacings`, `edge_statistics`,
`non_hermitian`, `wishart`) instead of one `paper_replications/` folder.
They no longer save `*_replication.png` files, the committed copies are
gone, and `filename_pattern` in `docs/source/conf.py` is plain `/plot_`.
`rmt.validation.sine_kernel.CorrelationValidationResult` now has a
docstring.

**Gallery examples that check their physics** (formerly item 1). All 392
examples end with a `Check` cell asserting the closed form or known value
they illustrate, and CONTRIBUTING.md requires one of new examples. Writing
the checks turned up two library bugs, now fixed
(`exact_deflection_angle` was low by `1.5 b / r_far`; `two_stream_ic` set
the beams in opposite halves of the box), and 16 examples that did not
show their physics (see CHANGELOG). Two questions were left open, both
fixed since (see Unreleased): `Percolation2D.fractal_dimension`
overestimated `d_f`, and `weibel_growth_rate` peaked at `k = 0`.

**Semiclassical history to 15 breakthroughs** (formerly item 1). The page
went from 7 entries to 17, each with its own example: Weyl's law, Einstein's
torus quantization, the Langer correction (`langer_corrected_wkb`), Feynman's
path integral, Balian and Bloch's level density
(`balian_bloch_level_density`), Heller's thawed Gaussians
(`thawed_gaussian_propagate`), Berry's random waves, the Ehrenfest time,
Heller's time-dependent spectroscopy, and Bogomolny's transfer operator
(`core.bogomolny`). Miller's classical S-matrix and Davis and Heller's
dynamical tunnelling were not done.

**Missing canonical topics** (formerly item 4). Each topic has a history
entry and a gallery example that asserts the physics it shows.
- **statphys**: Swendsen-Wang updates (`Ising2D.sweep(algorithm="swendsen-wang")`),
  Wang-Landau sampling (`WangLandauIsing`, checked against the exact 4x4
  density of states), and path-integral Monte Carlo of a particle in a
  harmonic or quartic well (`PathIntegralParticle`). The 1D Bose gas was
  not done.
- **chaos**: `Kuramoto` with the closed-form `r = sqrt(1 - 2γ/K)`, and the
  Hopf bifurcation (`HopfNormalForm`, `Brusselator`).
- **fluids**: Rayleigh-Bénard convection, with the onset simulated at
  657.5 between stress-free walls (`RayleighBenard2D`, on the periodic
  pseudo-spectral grid) and at 1708 between rigid walls
  (`RayleighBenardWalls2D`, Fourier-Chebyshev); the shallow-water equations
  (dam break against Ritter and Stoker, Rossby adjustment); and K41 as the
  k^(-5/3) spectrum of forced 2D (`ForcedTurbulence2D`, inverse cascade)
  and 3D (`ForcedTurbulence3D`, 64^3, forward cascade) turbulence.
- **optics**: a new characteristic-matrix module, `optics.thin_films`
  (the existing transfer matrices were ray ABCD matrices only), for
  antireflection coatings, Fabry-Pérot cavities and 1D photonic band gaps,
  and `optics.nonlinear` for second-harmonic generation and phase matching.
- **astro**: 1D SPH on Sod's tube (`SPH1D`, against the new
  `fluids.exact_riemann_solution`), and the grey atmosphere (`GreyAtmosphere`)
  with the Eddington approximation, the Hopf function and limb darkening.
  The collapsing polytrope was not done.
- **relativity**: `KerrNewmanBlackHole`, with photon orbits, the analytic
  and ray-traced shadow, and charged-particle geodesics.
- **quantum**: TEBD on matrix product states (`MPS`, `tebd`), checked
  against `condensed.spin_chains`, and `QuantumCircuit` with Deutsch-Jozsa,
  the quantum Fourier transform with Shor period finding, and Grover search.
