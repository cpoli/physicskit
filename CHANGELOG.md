# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `statphys`: the epsilon expansion (`chapters/epsilon_expansion.py`,
  Kardar's *Statistical Physics of Fields*, chapter 5):
  `lgw_beta_functions`, `lgw_angular_factor`, `gaussian_fixed_point`,
  `wilson_fisher_fixed_point`, `lgw_scaling_eigenvalues`,
  `epsilon_expansion_exponents`, `lgw_flow` and `lgw_critical_t`, with a
  history entry and an example for Wilson and Fisher (1972).
- `nuclear`: gamma decay (`gamma.py`, Krane chapter 10):
  `weisskopf_rate` for any `EL` or `ML`, `internal_conversion_coefficient`
  (Krane's K-shell Born estimate), `gamma_recoil_energy` and
  `mossbauer_fraction` (Lamb-Mössbauer factor of a Debye solid), with
  history entries and examples for Weisskopf (1951) and Mössbauer (1958).
- `nuclear`: a new domain (Krane). Radioactivity, alpha decay, the
  liquid-drop and shell models and Rutherford scattering move here from
  `particle`; new `stopping` (Bethe stopping power, CSDA range, Bragg
  curve), `forces` (Yukawa potential and range), `deuteron` (square-well
  bound state), `reactions` (Breit-Wigner cross section) and `fission`
  (fissility, deformation energy, Bohr-Wheeler barrier). The old
  `physicskit.particle.nuclear`, `particle.decays`, `particle.scattering`
  and `particle.visualizers` imports keep working. Nuclear examples move
  to `examples/nuclear/` and their history entries to a new
  "Breakthroughs in Nuclear Physics" page.
- `quantum`: `clebsch_gordan`, `couple_spins` and
  `hyperfine_splitting_hydrogen` (`chapters/angular_momentum.py`);
  `landau_zener_probability`, `landau_zener_sweep`, `berry_phase` and
  `spin_coherent_state` (`chapters/adiabatic.py`).
- `classical`: `DrivenDampedOscillator` with its resonance curve, and the
  brachistochrone in `systems/variational.py`.
- `fluids`: capillary-gravity water waves and the Kelvin wake
  (`systems/water_waves.py`); circular Couette flow, Rayleigh's
  criterion and the narrow-gap Taylor-Couette onset.
- `chaos`: `CircleMap`, `winding_number` and `mode_locking_interval`;
  `PecoraCarrollLorenz` with conditional Lyapunov exponents, and
  `ogy_control` for the Hénon map.
- `rmt`: `spectral_form_factor` and `spectral_form_factor_theory`.
- `condensed`: semiconductors (`semiconductors.py`: intrinsic and doped
  carrier densities, `pn_junction` in the depletion approximation,
  `solve_pn_poisson`, `shockley_current`); dia-, para- and
  ferromagnetism with magnons (`magnetism.py`: Brillouin and Langevin
  functions, Curie, Pauli, Landau and Langevin susceptibilities,
  `weiss_magnetization`, `magnon_dispersion`, Bloch's `T^(3/2)` law);
  `kronig_penney_bands`, `kronig_penney_band_edges` and
  `nearly_free_electron_bands` in `models.py`; and the Josephson effect
  (`josephson.py`: `rcsj_trajectory`, `rcsj_iv_curve` with hysteresis and
  Shapiro steps, `squid_critical_current`, `FLUX_QUANTUM`).
- `chaos`: `DrivenPendulum` takes a constant `torque` (default 0).
- `relativity`: special relativity in `c = 1` (`chapters/special.py`:
  `lorentz_transform`, `velocity_addition`, `relativistic_doppler`,
  `aberration_angle`, `proper_time`, `rindler_worldline`,
  `spacetime_interval`, time dilation, length contraction and the
  Michelson-Morley fringe shift) and `plot_minkowski_diagram`
  (`visualizers/spacetime_diagrams.py`).
- `fields`: Faraday induction (`induction.py`: `mutual_inductance`,
  `coaxial_loops_mutual_inductance`, `motional_emf`, `rl_transient`);
  radiation from point charges (`radiation.py`:
  `lienard_wiechert_fields`, `larmor_power`, `lienard_power`,
  `linear_acceleration_pattern`, `peak_emission_angle`); and fields in
  matter (`matter.py`: `solve_poisson_dielectric`,
  `bound_charge_density`, `magnetized_body_field`).
- `particle`: the quark model (`quark_model.py`: SU(3) weight diagrams,
  `gell_mann_okubo`, `decuplet_equal_spacing`,
  `baryon_magnetic_moment`); the nuclear shell model and alpha decay in
  `nuclear.py` (`shell_model_levels`, `shell_closures`,
  `last_nucleon_spin_parity`, `gamow_factor`, `alpha_half_life`,
  `geiger_nuttall_fit`). The Cockcroft-Walton example calls
  `gamow_factor`.
- History entries and gallery examples: Michelson and Morley 1887,
  Einstein 1905, Minkowski 1908; Faraday 1831 (with Neumann 1845),
  Faraday's dielectrics 1837 (with Mossotti 1850 and Clausius 1879),
  Larmor 1897, Liénard and Wiechert 1898-1900; Geiger and Nuttall 1911,
  Goeppert Mayer and Haxel, Jensen and Suess 1949, Gell-Mann and Ne'eman
  1961, quarks and the Omega-minus 1964.
- History entries and gallery examples: Langevin 1905, Weiss 1907, Bloch
  1930 (spin waves), Kronig and Penney 1931, Wilson 1931, Shockley 1949,
  Josephson 1962.
- History entries and gallery examples for each: Wigner 1931, Ewen and
  Purcell 1951, Landau and Zener 1932, Berry 1984, Euler 1739, Bernoulli
  1696, Airy 1841, Kelvin 1887, Taylor 1923, Arnold 1961, Jensen, Bak and
  Bohr 1983, Pecora and Carroll 1990, Ott, Grebogi and Yorke 1990, and
  Berry 1985.
- `plasma`: collisions, resistivity and diffusion (`collisions.py`, Chen
  chapter 5): `coulomb_logarithm`, `electron_ion_collision_frequency`,
  `spitzer_resistivity`, `ambipolar_diffusion_coefficient`,
  `classical_cross_field_diffusion`, `bohm_diffusion` and
  `simulate_ambipolar_slab_decay`. History entries and gallery examples:
  Bohm 1949 and Spitzer and Härm 1953, plus an ambipolar slab-decay example.
- `optics`: polarization (`polarization.py`, Hecht chapters 4 and 8):
  `jones_vector`, `linear_polarizer`, `wave_plate`, `rotator`,
  `stokes_parameters`, `stokes_vector`, `degree_of_polarization`,
  `mueller_matrix`, and the closed-form `fresnel_coefficients`,
  `brewster_angle` and `critical_angle`. History entries and gallery
  examples: Malus 1809, Brewster and Fresnel 1815-1823, Stokes 1852 and
  Jones 1941.
- `astro`: `main_sequence_lifetime`, `isothermal_core_pressure`,
  `isothermal_core_max_pressure` and `schonberg_chandrasekhar_limit` in
  `stellar_structure.py`, and `constants.SOLAR_LUMINOSITY_W`. History
  entry and gallery example: Schönberg and Chandrasekhar 1942.
- Docs: a "Coverage" section (`docs/source/coverage/`) with one page per
  domain that maps each chapter of the domain's textbook to its modules
  and gallery examples, marked covered, partly covered, missing (with
  the ROADMAP item that fills it) or covered by a sibling kit.

### Changed

- Building the documentation runs only the new gallery examples and those that ran code
  changed since; the other plots are reused.
- CI runs only the tests affected by a push or pull request
  (`docs/affected_tests.py`), on Linux. Every test, with coverage and on macOS too,
  runs nightly and before a release, which is not published if one fails.

### Removed

- CI no longer builds or deploys the docs: the `Docs` workflow
  (`.github/workflows/docs.yml`) and the release workflow's `gh-pages`
  rebuild are gone. `docs/select_examples.py` stays for local builds, and
  `gh-pages` is updated by hand.

### Fixed

- `quantum.is_hermitian` now treats `atol` as a purely absolute tolerance
  instead of also applying NumPy's default relative tolerance.
- The documentation homepage declares the site root, not `/index.html`, as
  its canonical URL, `og:url` and sitemap entry, so search engines can
  index the address that other sites link to.
- `optics.multilayer_response` returned the complex conjugate of the
  reflection phase under total internal reflection (for example +95.7
  instead of -95.7 degrees for s light at 60 degrees from glass into air):
  the exit medium's cosine now takes the decaying branch. Reflectances
  were not affected.

## [0.4.1] - 2026-11-02

### Added

- Python 3.15 is tested in CI on Linux and macOS and listed in the
  classifiers.
- `paper/` holds a manuscript describing physicskit, with its validation
  against QuTiP, Astropy and SciPy (`paper/validation/run_all.py`),
  benchmarks and figures.
- The docs publish a `sitemap.xml` and OpenGraph metadata for link
  previews (`sphinx-sitemap` and `sphinxext-opengraph`, now in the `docs`
  extra), and count page views with GoatCounter.
- The docs front page and the README link to the sibling toolkits
  (blockchainkit, chemistrykit, earthsciencekit, engineeringkit,
  financialkit, mathematicskit, tbkit).
- The README gives the conda-forge install line
  (`conda install -c conda-forge physicskit`) and a conda-forge badge.

### Changed

- All workflows use the Node 24 majors of `checkout`, `setup-python`,
  `upload-artifact`/`download-artifact` and `codecov-action`. `ci.yml` and
  `benchmarks.yml` cancel superseded runs, and pytest runs with
  `--dist worksteal`, so CI takes about 13 minutes instead of 28.
- `classical.LagrangianEngine` no longer runs `sympy.simplify` on the
  expressions it only compiles (the accelerations, Hamilton's equations
  and the velocities), and lambdifies with `cse=True`, so building a
  system takes far less time. The displayed `mass_matrix` and `H_expr`
  are still simplified.
- `quantum.plot_complex_wavefunction` and `animate_density` draw the
  phase-coloured density as one `PolyCollection` instead of one
  `fill_between` per grid segment.
- The `bench` extra pins `pytest<9.2`: pytest 9.2 removed
  `Node._nodeid`, which pytest-benchmark 5.3.0 still reads. The `docs`
  extra needs `sphinx-gallery>=0.17` and `joblib`, and `test` needs
  `pytest-xdist>=3.2`.
- The gallery examples `optics/quantum_optics/plot_ladder_operators.py`
  and `rmt/gaussian_ensembles/plot_anderson_localization.py`, whose file names were also used
  by examples in `quantum` and `condensed`, are now
  `plot_field_quantization_ladder_operators.py` and
  `plot_power_law_banded_localization.py`.
- All README badges are served from badgen, since GitHub's image proxy
  timed out on shields.io.
- The `Docs` workflow (`.github/workflows/docs.yml`) runs again. On a
  pull request it executes only the gallery examples the PR changes, or
  that import a module it changes (`docs/select_examples.py`, passed to
  `docs/source/conf.py` as `PHYSICSKIT_GALLERY_PATTERN`), and reuses the
  cached gallery of the last `main` build for the rest. A push to `main`
  does the same against the commit of the last passing `main` build. The
  nightly run and manual runs execute the full gallery, and the numba
  cache is kept between runs. The nightly run skips the build when a full
  build already passed on the same sources and installed package
  versions.
- `.github/workflows/release.yml` creates the GitHub Release and
  rebuilds `gh-pages` as soon as the build passes, instead of only after
  the PyPI upload, so a PyPI failure no longer leaves a tag with no Release
  and no Zenodo DOI. Running the workflow by hand is a dry run that
  publishes a `.dev` build to TestPyPI. The CHANGELOG section for the tag
  is now checked before anything is published.
- `physicskit.plasma.weibel_growth_rate` and `weibel_fastest_growing_mode`
  take a new required keyword `v_th_par`, the parallel thermal speed.
  `simulate_weibel_filamentation` and `animate_weibel_filamentation` take
  `c` (default 1.0, so `x` is in skin depths) and `v_th_par` (default 0.1),
  and snap their seeded wavenumbers to Fourier harmonics of the periodic
  `x` grid.

### Fixed

- `weibel_growth_rate` returned `gamma^2 = omega_pe^2 (A - 1) - k^2 c^2`,
  which peaks at `k = 0`, where the Weibel rate actually vanishes. It now
  returns the small-growth kinetic limit for a bi-Maxwellian (Davidson
  1983), `gamma = sqrt(2/pi) k v_th_par / A * (A - 1 - k^2 c^2 / omega_pe^2)`,
  which is zero at `k = 0`, peaks at `k c / omega_pe = sqrt((A - 1) / 3)` and
  keeps the old cutoff. `weibel_fastest_growing_mode` returns that peak
  instead of `k = 0`. `simulate_weibel_filamentation` used the SI speed of
  light on a grid of a few units, so the whole domain spanned about 1e-8 of
  a wavelength of any seeded mode and no filaments formed. The Weibel gallery example now checks the measured
  growth rate of the dominant mode against `weibel_growth_rate`.
- `statphys.Percolation2D.fractal_dimension` returned `log M / log R_g` for
  the largest cluster of each realization. That ratio carries a finite-size
  offset and gave up to 2.26 at `L = 128`, above the plane's dimension of 2.
  It now fits the slope of `log M(R)` against `log R` for the spanning
  cluster at `p_c` (the sandbox method: mass inside discs of growing radius
  around points on the cluster, for `4 <= R <= max(L/8, 8)`), averaged over
  the `n_trials` realizations that span. It gives 1.88 at `L = 256`,
  against the exact `91/48 ≈ 1.896`. The signature is unchanged. The
  percolation gallery example now checks it.

## [0.4.0] - 2026-10-03

### Added

- `physicskit.semiclassical.langer_corrected_wkb`, radial WKB energies with
  Langer's `l(l+1) -> (l+1/2)^2` replacement (exact for hydrogen and the 3D
  oscillator), or without it for comparison.
- `physicskit.semiclassical.thawed_gaussian_propagate` and
  `thawed_gaussian_wavefunction`, Heller's 1975 thawed Gaussian wavepacket
  propagator. The width is integrated in its linear tangent-map form, so it
  stays regular over many periods of an anharmonic well.
- `physicskit.semiclassical.balian_bloch_counting_function` and
  `balian_bloch_level_density`, the smoothed level density of a 2D billiard
  with perimeter, corner and curvature terms.
- `physicskit.semiclassical.core.bogomolny`, with
  `bogomolny_transfer_operator` (Bogomolny's 1992 operator on the boundary
  of a convex billiard) and `bogomolny_quantization_function`.
- Ten semiclassical history entries, bringing the page to 17: Weyl's law
  (1911), Einstein's torus quantization (1917), the Langer correction
  (1937), Feynman's path integral (1948), Balian-Bloch (1972), Heller's
  thawed Gaussians (1975), Berry's random-wave conjecture (1977), the
  Ehrenfest time (1978), Heller's time-dependent spectroscopy (1981) and
  Bogomolny's transfer operator (1992), each with its own gallery example
  (the Feynman entry uses the existing
  `plot_feynman_paths_classical_limit.py`). The new examples are in
  `wkb/`, `gutzwiller/`, `propagators/`, `scarring/` and a new `ehrenfest/`
  section.
- Canonical topics from roadmap item 4, each with a history entry and its
  own gallery example that asserts the physics it shows:
  - `statphys`: Swendsen-Wang cluster updates
    (`Ising2D.sweep(algorithm="swendsen-wang")`), `WangLandauIsing` with
    `ising_density_of_states_exact` and `canonical_from_density_of_states`,
    and path-integral Monte Carlo (`PathIntegralParticle`,
    `harmonic_x2_exact`, `harmonic_x2_primitive`).
  - `chaos`: `Kuramoto` with `kuramoto_order_parameter_lorentzian`, and the
    Hopf bifurcation (`HopfNormalForm`, `Brusselator`).
  - `fluids`: forced 2D turbulence (`ForcedTurbulence2D`,
    `kolmogorov_kraichnan_spectrum`), Rayleigh-Bénard convection
    (`RayleighBenard2D`, `rayleigh_benard_critical` with the exact rigid-wall
    1707.76, `rayleigh_benard_growth_rate_free`), the shallow-water equations
    (`shallow_water_1d`, `dam_break_exact`, `rotating_shallow_water_1d`,
    `geostrophic_adjustment_steady`), and `exact_riemann_solution` for the
    1D Euler equations.
  - `optics`: `optics.thin_films` (characteristic-matrix
    `multilayer_response`, `quarter_wave_stack`, the Airy function and
    finesse, `bloch_wavenumber`, `quarter_wave_band_gap`) and
    `optics.nonlinear` (second-harmonic generation with quasi- and
    birefringent phase matching).
  - `astro`: 1D smoothed-particle hydrodynamics (`SPH1D`) on Sod's tube,
    and grey radiative transfer (`GreyAtmosphere`, `eddington_temperature`,
    `eddington_limb_darkening`, `emergent_intensity`).
  - `relativity`: `KerrNewmanBlackHole`, with photon orbits, the analytic
    and ray-traced shadow, and charged-particle geodesics.
  - `quantum`: `QuantumCircuit` (Deutsch-Jozsa, the quantum Fourier
    transform and Shor period finding, Grover search) and TEBD on matrix
    product states (`MPS`, `tebd`), checked against
    `condensed.spin_chains`.
- 19 history entries for these topics: statphys (Swendsen-Wang, path-integral
  Monte Carlo, Wang-Landau), chaos (Andronov-Hopf, Kuramoto), fluids
  (Saint-Venant, Rayleigh-Bénard, Rossby adjustment), optics (Fabry-Pérot,
  antireflection coatings, Franken's SHG, photonic band gaps), astro (grey
  radiative transfer, SPH), relativity (Kerr-Newman), and quantum
  (Deutsch-Jozsa, TEBD, Shor, Grover).
- Every gallery example (all 392) now ends with a `Check` cell that asserts
  the physics it shows against a closed form or known value, so the docs
  build fails when an example stops showing it. CONTRIBUTING.md now asks
  the same of new examples.

### Changed

- Releases are automated: pushing a `vX.Y.Z` tag runs
  `.github/workflows/release.yml`, which checks the tag against
  `physicskit.__version__` and `CITATION.cff`, builds the wheel and sdist,
  publishes to PyPI with trusted publishing, creates the GitHub Release
  from the CHANGELOG section and rebuilds `gh-pages`. `docs.yml` also
  deploys `gh-pages` on every push to `main`, so the hosted docs follow
  `main` between releases. CONTRIBUTING.md has a "Releasing" section.
- The 20 `physicskit.rmt` gallery examples follow the same convention as
  every other subpackage: `examples/rmt/paper_replications/*_demo.py` are
  now `plot_*.py` scripts, titled after their breakthroughs, in
  `gaussian_ensembles/`, `spacings/`, `edge_statistics/`, `non_hermitian/`
  and `wishart/`. They no longer write `*_replication.png` to the working
  directory, and those committed images (and their unused copies in
  `docs/source/_static/images/`) are removed.
- The Kolmogorov 1941 gallery example (`plot_turbulent_cascade.py`) now
  forces the flow to a statistically steady state, where the inverse
  cascade has a measured `k^(-5/3)` range; it previously used decaying
  turbulence, which has no steady flux. The Wolff history entry no longer
  re-describes Swendsen-Wang, which has its own entry.
- The wheel no longer ships the `tests/` packages (215 files). The sdist
  still includes the full test suite, via a new `MANIFEST.in`, minus the
  RMT test caches (`physicskit/rmt/tests/.physicskit.rmt_test_cache` and
  `.rmtkit_test_cache`), which the tests regenerate on a cache miss; this
  shrinks the sdist from about 43 MB to under 1 MB.
- `mypy` now checks the whole package and is blocking in CI, with
  `check_untyped_defs`, `strict_equality` and `warn_unreachable` on for all
  library code (tests are checked at the signature level). The advisory
  whole-package job is merged into the blocking one. Parameters that
  defaulted to `None` without `Optional` are now annotated as optional, and
  `invariant_mass`/`boost_to_com` raise `ValueError` on an empty input
  instead of `AttributeError`.

### Fixed

- `relativity.exact_deflection_angle` now adds the flat-space angles the
  ray still has to turn at its finite start and end radii. It was low by
  about `1.5 b / r_far`, 7% at `b = 200 M`, which put it below even the
  weak-field `4M/b`.
- `plasma.two_stream_ic` interleaves the two beams. It gave one beam the
  left half of the box and the other the right half, so they collided
  head-on instead of streaming through each other. The growth rate now
  matches cold-beam theory.
- Gallery examples that, once checked, did not show the physics they
  describe:
  - `plot_dielectric_slab_propagation.py` launched its pulse away from the
    slab and stopped before it crossed; the pulse now goes toward the slab
    and the reflected and transmitted amplitudes match Fresnel's.
  - `plot_01_landau_damping.py` used 4000 particles, too few for the field
    energy to rise above the particle noise; with 500,000 it decays at
    Landau's rate. `plot_02_two_stream_instability.py` now runs to
    saturation.
  - `plot_edwards_anderson_frustration.py` measured an overlap near zero at
    every temperature (frozen replicas); it now averages over disorder on
    smaller, equilibrated lattices.
  - `plot_potts_order_of_transition.py` stayed in one phase at `T_C`; it
    now shows both coexisting q = 8 phases at Baxter's energies.
  - `plot_percolation_threshold.py` estimates `d_f` from `M ~ L^{d_f}`
    (1.87, against 91/48). `Percolation2D.fractal_dimension`, which it used
    before, gives 2.26, more than the dimension of the plane.
  - `plot_btw_avalanches.py` compared the toppling-size cutoff with `D = 2`;
    it is `D ~ 2.75`.
  - `plot_intermittency.py` truncated the tangent bifurcation to 3.8284,
    which flattened the laminar-length exponent to 0.38; with
    `1 + sqrt(8)` it is the expected -1/2.
  - `plot_lyapunov_divergence.py` started the Lorenz pair off the
    attractor and fitted 0.26; it now starts on it and gets about 0.9.
  - `plot_ellipse_billiard.py` labelled a hyperbolic-caustic orbit as
    elliptical.
  - `plot_interactive_orbit_and_shadow.py` showed a plunging orbit as a
    bound rosette; it now uses a bound one.
  - `plot_gaussian_beam_through_lens.py` printed the beam width at the
    grid point nearest the focus (0.005) as the new waist (3.2e-5).
  - `plot_bound_states_numerov.py` missed the well's barely bound fifth
    state; `plot_gpe_ground_state_relaxation.py` stopped before the ground
    state had converged.
  - `plot_02_boris_pusher.py` plotted the distance from the start point as
    the distance from the guiding center.
  - The double-pendulum animation in `plot_01_side_by_side_animation.py`
    used `dt = 0.1`, where the implicit midpoint solve diverged to NaN.

## [0.3.0] - 2026-09-30

### Added

- `physicskit.chaos.ForcedVanDerPol`, the forced Van der Pol oscillator
  `x'' - mu(1 - x^2)x' + x = A cos(omega t)`, with a parallel
  `stroboscopic_map` that samples many trajectories once per forcing
  period. Its defaults (`mu=10`, `omega=2.5`, `A = 0.58*omega*mu`) are in
  the Cartwright-Littlewood regime where stable subharmonics of period
  3T and 5T coexist.
- Gallery example "Cartwright-Littlewood: Chaos in the Forced Van der Pol
  Oscillator" (`plot_cartwright_littlewood_forced_van_der_pol.py`),
  showing the two coexisting periodic motions, their interleaved basins,
  and an orbit on the chaotic "bad" set tracked along the basin boundary.
- Chaos history entry "1945 -- 1949 -- Cartwright, Littlewood, and
  Levinson: Chaos in the Forced Van der Pol Oscillator", covering the 1927
  van der Pol-van der Mark observation, the 1938 radar question, the 1945
  result, Levinson's 1949 model and its route to Smale's horseshoe. The
  Smale entry now points back to it.
- `physicskit.chaos.SmaleHorseshoe`, the piecewise-linear horseshoe map
  (contraction `lam < 1/2`, expansion `mu > 2`), with `fold` (image part-way
  through the fold), `inverse_step`, `survives` (points that stay in the
  square), closed-form `periodic_points`, `lyapunov_exponents` and
  `topological_entropy`.
- `physicskit.chaos.visualizers.animate_horseshoe_map`, animating the
  stretch, fold and escape of each iteration.
- Gallery example "Smale's Horseshoe Map: Stretch, Fold, and Return"
  (`plot_smale_horseshoe.py`).
- `physicskit.fluids.LatticeBoltzmannD2Q9`: a D2Q9 BGK lattice Boltzmann
  solver (numba collide-and-stream kernel, Guo body forcing, halfway
  bounce-back solid nodes, periodic lattice), with `lbm_viscosity`,
  `lbm_relaxation_time`, `lbm_equilibrium`, `D2Q9_VELOCITIES`,
  `D2Q9_WEIGHTS` and `LBM_SOUND_SPEED_SQUARED`.
- Fluids history entry "1986 -- 1992 -- From Lattice Gases to the Lattice
  Boltzmann Method" with its gallery example
  `examples/fluids/lattice_boltzmann/plot_lattice_boltzmann_bgk.py`.
- `physicskit.fluids` continuum mechanics: `heat_equation` (explicit
  FTCS with its stability bound enforced, or Crank-Nicolson; Dirichlet,
  Neumann or periodic walls; 1D-3D), `heat_equation_spectral`,
  `laplacian_matrix` and `gaussian_heat_solution`; linear acoustics with
  `acoustic_wave_1d` (closed or open pipe ends) and `acoustic_wave_2d`
  (rigid room), `pipe_mode_frequencies`, `pipe_mode_shape`,
  `rectangular_room_mode_frequencies` and `ideal_gas_sound_speed`; and 2D
  linear elasticity with `plane_elasticity_solve` (constant-strain
  triangles, plane stress or strain, returning `PlaneElasticityResult`),
  `elasticity_matrix`, `lame_parameters`, `rectangle_mesh`,
  `annulus_mesh`, `pressure_load`, `polar_stress` and
  `lame_thick_cylinder`.
- Fluids history entry "1807 -- 1822 -- Fourier's Heat Equation" with its
  gallery example `plot_fourier_heat_equation.py`, and the examples
  `plot_acoustic_pipe_and_room_modes.py` and
  `plot_lame_pressurized_cylinder.py`, in the new
  `examples/fluids/continuum_mechanics/` section.
- `physicskit.integrators.stochastic`: `euler_maruyama_step`/`_integrate`
  and `milstein_step`/`_integrate` for diagonal-noise Itô SDEs, using the
  shared `f(state, t, params)` callback convention and caller-supplied
  Wiener increments (`wiener_increments`), with a `save_every` stride; and
  `baoab_step`/`baoab_integrate`, the BAOAB splitting for underdamped
  Langevin dynamics with a `force(pos, t, params)` callback.
- `physicskit.statphys.BrownianMotion` (overdamped, optionally driven and
  trapped, with `measured_diffusion_coefficient` and `measured_mobility`),
  `LangevinDynamics` (underdamped; BAOAB by default, Euler-Maruyama
  optional), `OrnsteinUhlenbeck` (exact or Euler-Maruyama sampling, with
  closed-form mean, variance and autocovariance),
  `einstein_diffusion_coefficient`, and
  `stokes_einstein_diffusion_coefficient`. Units have `k_B = 1`.
- `physicskit.statphys.utils.fokker_planck`: `fokker_planck_operator`,
  `fokker_planck_1d` (mass-conserving finite volumes, reflecting walls,
  Crank-Nicolson or backward Euler), and `fokker_planck_stationary`.
- Statphys history entries "1914-1917 -- The Fokker-Planck Equation",
  "1930 -- The Ornstein-Uhlenbeck Process" and "1944-1955 -- Itô's
  Stochastic Calculus and the Euler-Maruyama Scheme", each with its own
  gallery example in the new `examples/statphys/stochastic_processes/`
  section (`plot_fokker_planck_equation.py`,
  `plot_ornstein_uhlenbeck_process.py`,
  `plot_ito_euler_maruyama_milstein.py`).
- `physicskit.fields.electrostatics`: `coulomb_potential`/`coulomb_field`
  (point-charge superposition), `solve_poisson` (Jacobi or SOR relaxation
  on 2D/3D grids with fixed-voltage conductor cells, returning a
  `PoissonSolution`), `solve_poisson_fft` (periodic FFT or grounded-box
  type-I sine transform), `electric_field_from_potential`, the method of
  images (`image_charges_plane`, `image_charges_sphere`,
  `induced_charge_density_plane`, `induced_charge_density_sphere`), and
  the multipole expansion (`multipole_moments` returning
  `MultipoleMoments`, `multipole_potential`, `dipole_field`). SI units.
- `physicskit.fields.magnetostatics`: `biot_savart_field` for polyline
  wires (each straight segment integrated in closed form),
  `circular_loop_path`, `solenoid_path`, and the closed forms
  `loop_axial_field`, `solenoid_axial_field`, `infinite_wire_field`,
  `magnetic_dipole_field`.
- Fields history entries "1782 -- 1785 -- Legendre, Laplace, and the
  Multipole Expansion", "1785 -- Coulomb's Inverse-Square Law", "1813 --
  Poisson's Equation", "1820 -- The Biot-Savart Law" and "1828 -- Green's
  Functions and the Method of Images", each with its own gallery example
  in the new `examples/fields/statics/` section
  (`plot_laplace_legendre_multipole_expansion.py`,
  `plot_coulomb_inverse_square_law.py`,
  `plot_poisson_equation_relaxation.py`,
  `plot_biot_savart_loop_and_solenoid.py`,
  `plot_green_method_of_images.py`).
- `physicskit.units`: explicit natural-unit systems. `UnitSystem` is
  fixed by anchors (constants set to 1 plus user-chosen scales) and
  refuses to convert a dimension those anchors leave undetermined.
  Presets `astro_units` (G=1), `geometrized_units` (G=c=1),
  `quantum_units` (hbar=1) and `statphys_units` (k_B=1) have no hidden
  default scales; `natural_units` builds any other combination.
  `to_si`/`from_si` convert values, and `to_pint`/`from_pint` interoperate
  with pint when it is installed (new `units` extra).
- `physicskit.results.Result`, a shared container (`times`, `states`,
  `metadata`, `units`, `unit_system`, extra named `arrays`) that converts
  its dimensioned arrays between unit systems (`convert`, `to_si`).
  Opt-in adapters wrap the result shapes subpackages already return:
  `from_integrator` (shared integrators and chaos flows),
  `from_simulation_result` (classical), `from_map_orbit` (chaos maps),
  `from_eigen_result` (quantum) and `from_spectrum` (rmt). Subpackages
  are unchanged.
- `physicskit.io.save`/`load` for `Result`: `.npz` always (loaded with
  `allow_pickle=False`), HDF5 when h5py is installed (new `hdf5` extra).
  Files carry a format version.
- `physicskit.units.SI`, the SI unit system.
- `benchmarks/`: pytest-benchmark timings for the shared integrators
  (`rk4`, `leapfrog`, `yoshida4`, `dopri5`) and three representative
  solvers (`statphys.Ising2D`, `fluids.NavierStokes2D`,
  `quantum.NumerovSolver`), each also checking a closed-form result. New
  `bench` extra; CI smoke-runs them on PRs and keeps timed results from
  `main` as artifacts.
- Long-form tutorials for `chaos` ("Measuring Chaos"), `rmt` ("Random
  Matrix Universality"), `plasma` ("Plasma Physics from One Particle to
  Kinetic Theory"), `fluids` ("A Tour of Fluid Flow Regimes") and
  `relativity` ("Black Holes, Orbits and Ringdowns in Geometrized
  Units"), using only the public API. Every printed number was checked
  by running the page's code, and each is compared against a closed-form
  or published value.
- A "Units and conventions" docs page (each subpackage's unit system,
  plus `physicskit.units`/`results`/`io` usage and reference), and a
  Tutorials section in the docs navigation listing every tutorial.
- A stability and deprecation policy in `CONTRIBUTING.md` ahead of 1.0.
- `physicskit.particle` compact U(1) lattice gauge theory
  (`physicskit.particle.lattice_gauge`): the numba Metropolis simulation
  `U1LatticeGauge` (2D/3D, plaquettes, Wilson loops, gauge transforms,
  binned measurements), the exact 2D results `u1_2d_wilson_loop_exact`
  and `u1_2d_string_tension`, and `creutz_ratio`.
- Gallery example "Wilson's lattice gauge theory: Wilson loops and the
  confining area law" (`examples/particle/qcd/`) and particle history entry
  "1974 -- Wilson's Lattice Gauge Theory and the Area Law".
- `physicskit.quantum` restricted Hartree-Fock
  (`physicskit.quantum.chapters.hartree_fock`, atomic units):
  `restricted_hartree_fock` / `HartreeFockResult` (Roothaan SCF), the
  s-type Gaussian basis `GaussianS`, `sto3g_1s`, `STO3G_ZETA`,
  `even_tempered_s_basis`, and the closed-form integrals `overlap_matrix`,
  `kinetic_matrix`, `nuclear_attraction_matrix`,
  `electron_repulsion_tensor`.
- Gallery example "Hartree-Fock: the self-consistent field for H₂ and
  helium" (`examples/quantum/atoms_molecules/`) and quantum history entry
  "1928-1930 -- Hartree and Fock: The Self-Consistent Field".
- `physicskit.optics.LaserRateEquations` (threshold, gain clamping, exact
  steady state with spontaneous emission, relaxation oscillations) and
  `physicskit.optics.MaxwellBloch` (Haken's single-mode Maxwell-Bloch
  laser, its lasing and second/chaotic thresholds), both integrated with
  the shared numba `rk4_integrate` (`physicskit.optics.lasers`).
- Gallery examples "Schawlow and Townes: the lasing threshold from the
  laser rate equations" and "Haken's laser-Lorenz analogy: Maxwell-Bloch
  dynamics and laser chaos" (`examples/optics/lasers/`), with optics
  history entries "1958 -- Schawlow and Townes: The Optical Maser and the
  Lasing Threshold" and "1975 -- Haken: The Laser-Lorenz Analogy and Laser
  Chaos". The Maiman (1960) entry now points to the 1958 entry for the
  gain medium.
- `physicskit.condensed` lattice dynamics (`physicskit.condensed.phonons`):
  `monatomic_chain_dispersion`, `diatomic_chain_dispersion`,
  `square_lattice_dynamical_matrix`, `square_lattice_phonon_dispersion`,
  `lattice_heat_capacity`, `debye_heat_capacity`, `debye_temperature`.
- `physicskit.condensed` electronic transport
  (`physicskit.condensed.transport`): `drude_conductivity`,
  `drude_ac_conductivity`, `drude_conductivity_tensor`,
  `hall_coefficient`, `fermi_window`, and the relaxation-time Boltzmann
  solver `boltzmann_transport` / `BoltzmannTransport` (conductivity,
  Seebeck and electronic thermal conductivity for any sampled band).
- Gallery examples "Born and von Karman: phonon dispersion of crystal
  lattices", "Debye's heat capacity and the T³ law"
  (`examples/condensed/phonons/`), "The Drude model: conductivity and the
  Hall effect" and "Sommerfeld's electron gas: the Wiedemann-Franz law and
  thermopower" (`examples/condensed/transport/`), with condensed history
  entries "1900 -- Drude's Theory of Metals", "1912 -- Born and von
  Karman: Lattice Dynamics and Phonons", "1912 -- Debye's Theory of the
  Heat Capacity of Solids", and "1927-1928 -- Sommerfeld's Electron Gas
  and Boltzmann Transport".
- `physicskit.quantum` relativistic quantum mechanics
  (`physicskit.quantum.chapters.relativistic`, units hbar = c = 1):
  `klein_gordon_dispersion`, `klein_gordon_plane_wave`, `gamma_matrices`,
  `dirac_hamiltonian`, `dirac_plane_wave_spinor`, the Dirac hydrogen
  levels `dirac_hydrogen_energy` and `fine_structure_expansion`, and the
  Klein-paradox step coefficients `dirac_step_scattering` and
  `klein_gordon_step_scattering`.
- `physicskit.quantum` 3D scattering theory
  (`physicskit.quantum.chapters.scattering`): `momentum_transfer`,
  `born_amplitude`, `yukawa_born_amplitude`, `partial_wave_phase_shifts`
  (Calogero variable-phase method), `born_phase_shifts`,
  `hard_sphere_phase_shifts`, `partial_wave_amplitude`,
  `partial_wave_cross_section`.
- Gallery examples "The Dirac equation and the fine structure of
  hydrogen", "Klein's paradox: relativistic particles at a tall potential
  step" (`examples/quantum/relativistic/`), "The Born approximation:
  Rutherford scattering from quantum mechanics" and "Partial-wave
  analysis: phase shifts of the hard sphere and the square well"
  (`examples/quantum/scattering/`), with quantum history entries "1926 --
  Born's Collision Theory and the Born Approximation", "1927 -- Faxen and
  Holtsmark: Partial-Wave Analysis", "1928 -- The Dirac Equation and the
  Fine Structure of Hydrogen", and "1929 -- Klein's Paradox".
- `physicskit.condensed` exact diagonalization of spin-1/2 chains
  (`physicskit.condensed.spin_chains`): sparse `xxz_hamiltonian` and
  `tfim_hamiltonian` built in magnetization / parity symmetry sectors
  (`spin_chain_basis`), `lowest_eigenstates` and `energy_gap` (Lanczos),
  the entanglement tools `embed_state`, `entanglement_entropy`,
  `entanglement_profile`, `calabrese_cardy_entropy`, `fit_central_charge`,
  and the exact references `bethe_ansatz_xxx_ground_energy`,
  `tfim_free_fermion_spectrum`, `tfim_ground_state_energy`.
- Gallery examples "Bethe's ansatz for the Heisenberg antiferromagnetic
  chain", "The transverse-field Ising chain as free fermions", and
  "Calabrese-Cardy: logarithmic entanglement at criticality vs. the area
  law" (`examples/condensed/spin_chains/`), with condensed history entries
  "1931 -- Bethe's Ansatz for the Heisenberg Chain", "1961-1970 -- The
  Transverse-Field Ising Chain as Free Fermions", and "2004 -- Calabrese
  and Cardy: Entanglement Entropy at Criticality".
- `physicskit.quantum` open quantum systems
  (`physicskit.quantum.chapters.open_systems`): `lindblad_rhs`,
  `lindblad_superoperator`, `solve_lindblad` (exact propagation of the
  GKSL master equation), `lindblad_steady_state`, the Monte Carlo
  wavefunction unravelling `QuantumTrajectories` / `TrajectoryResult`,
  the Kraus channels `amplitude_damping_kraus`, `dephasing_kraus`,
  `apply_kraus`, `is_trace_preserving`, and the qubit helpers
  `sigma_minus`, `t1_t2_collapse_operators`.
- Gallery examples "The Lindblad master equation: T1 relaxation and T2
  dephasing" and "Quantum trajectories: the Monte Carlo wavefunction
  method" (`examples/quantum/open_systems/`), and quantum history entries
  "1976 -- Lindblad's Master Equation for Open Quantum Systems" and
  "1992 -- Dalibard, Castin, and Molmer: Quantum Trajectories".

### Changed

- The chaos history entry "1965 -- Smale's Horseshoe Map" now links the
  horseshoe example and `SmaleHorseshoe` instead of the Baker's map.
- Every history breakthrough now links its own gallery example(s); no
  example is linked from two breakthroughs any more. 37 shared examples
  were resolved:
  - Combined examples split into focused ones: Kepler / Newton
    (`plot_01_kepler_laws.py`, `plot_02_newton_universal_gravitation.py`;
    orbit determination and Hohmann renumbered to `plot_03`/`plot_04`),
    Oort-Zwicky / Rubin-Ford / NFW, Cockcroft-Walton / fission, positron /
    muon, the four resonance discoveries (J/psi, W and Z, top, Higgs),
    Jönsson's twin slit / wave-packet revivals.
  - Shared examples retitled for the one entry they now serve (e.g. the
    Lagrangian-engine example for Lagrange, the cylinder-with-lift example
    for Kutta-Joukowski, the SEMF example for Weizsäcker, now
    `plot_02_weizsacker_semf.py`), with new examples for the others.
  - New examples: least action, Poincaré's three-body section, KAM tori,
    KT energy-entropy, Bernoulli, Richardson's cascade, Maxwell's light,
    the photoelectric effect, Becquerel, Pauli's neutrino, Fermi's beta
    decay, Chadwick, Rochester-Butler V particles, Gargamelle, Debye
    screening, Vlasov reversibility, Planck's blackbody, Wilson-Sommerfeld,
    WKB on the quantum bouncer, Pauli's exclusion principle, Schrödinger's
    entanglement, the Van Vleck-Morette propagator in an anharmonic well,
    Gutzwiller for the quartic oscillator, Berry-Tabor, Heller's wavepacket
    spectroscopy, Einstein's quadrupole waves, ADM initial data,
    numerical-relativity remnants, the Eddington eclipse, Maxwell's velocity
    distribution, Alder-Wainwright MD, Gibbs's ensemble, the Langevin
    equation, and the Metropolis algorithm.
- README rewritten in the style of the sibling packages: a hero figure, a
  three-panel figure per subpackage, PyPI install instructions, a plotting
  quick start, per-subpackage numpy/scipy/numba notes and a Design section.
  `docs/make_readme_figure.py` and `docs/make_readme_subpackage_figures.py`
  regenerate the figures.
- The statphys history entries "1905 -- Einstein's Explanation of
  Brownian Motion" and "1908 -- The Langevin Equation" now also point to
  `BrownianMotion` and `LangevinDynamics`, and each links one more
  dedicated example (`plot_einstein_brownian_motion_mobility.py`,
  `plot_langevin_fluctuation_dissipation.py`).
- CI tests Python 3.13 and 3.14 as well as 3.10-3.12, and installs the
  `units`/`hdf5` extras so the pint and HDF5 paths are tested. Coverage is
  written to each run's job summary and uploaded to Codecov, whose badge
  replaces the hand-maintained README badge and coverage table.
- `mypy` is now blocking in CI for the typed core (`constants`,
  `integrators`, `units`, `results`, `io`), configured per module in
  `pyproject.toml`; `mypy` with no arguments runs exactly that check.
  Whole-package `mypy physicskit` stays advisory.
- `physicskit.fluids` is now exported from the top-level package
  (`import physicskit as pk; pk.fluids`), like every other subpackage.
  Previously it had to be imported explicitly.

### Fixed

- The double-slit gallery example (`plot_double_slit_propagation.py`)
  stopped at t = 0.24, before the packet reached the slits; it now runs to
  t = 2.0 and reads the fringes on a screen inside the transmitted wave.
- The trivial Kane-Mele case in the `z2_invariant` doctest, its test and
  the Z2 gallery example was gapless graphene (`lambda_so = lambda_v = 0`),
  where Z2 is ill-defined; it now uses a sublattice mass `lambda_v = 0.3`.

## [0.2.0] - 2026-09-25

### Fixed

- The shared `physicskit.integrators` (`rk4`, `leapfrog`/`velocity_verlet`,
  `yoshida4`, `dopri5`), `physicskit.chaos.visualizers.basins`, and
  `physicskit.semiclassical.core.propagators` kernels that take an njit
  callback as an argument were `@njit(cache=True)`. Their compiled
  signature includes the callback's dispatcher type, which is fresh for
  every factory-built system instance, so each run appended new,
  never-reused entries to the on-disk cache (`__pycache__` grew without
  bound, the cache never hit, and some Numba versions raise
  `ReferenceError: underlying object has vanished` when re-saving such an
  index). These kernels are no longer disk-cached; the callbacks
  themselves still are.
- `physicskit.integrators.dopri5_integrate` silently returned a trajectory
  that stopped short of `t_end` when `max_steps` ran out. It now emits a
  `RuntimeWarning` naming where it stopped.
- `physicskit.astro.lane_emden`'s default `xi_max=10` cut off every
  polytrope whose surface lies beyond it (e.g. `n=4`, `xi_1 = 14.97`;
  `n=4.5`, `xi_1 = 31.84`), contrary to its docstring, so
  `PolytropicStar` reported the wrong radius and mass for those indices
  with no error. The default is now `xi_max=1000` (enough for every
  `n <= 4.9`), `PolytropicStar` raises `ValueError` for `n >= 5` (infinite
  radius), and its mass uses a second-order surface derivative (tabulated
  `-xi_1^2 theta'(xi_1)` now matches to ~1e-6 instead of ~5e-4).
- `physicskit.relativity.FLRWCosmology.luminosity_distance_mpc` used the
  flat-space `D_L = (1+z) D_C` for every cosmology, although the class
  supports curvature; open/closed universes now use the transverse
  comoving distance (e.g. an open `Omega_m=0.3` dust universe at `z=1`:
  5872 Mpc, matching Mattig's formula, instead of 5590 Mpc).
- `physicskit.rmt.validation.check_universality` ignored its
  `ks_threshold` argument, and `UniversalityResult` had no pass/fail
  verdict despite the docstring promising one. `UniversalityResult` now
  stores `ks_threshold` and exposes a `passed` property.
- `physicskit.semiclassical.core.path_integral.feynman_phasor_partial_sums`
  now raises `ValueError` when `paths` and `actions` disagree in length,
  instead of ignoring `paths` entirely.
- `physicskit.astro.figure_eight_initial_conditions` had a dropped digit in
  the published Chenciner-Montgomery position (`0.9700436` for
  `0.97000436`), so the choreography missed periodicity by ~6e-4 per
  period instead of ~1e-5.
- `physicskit.fields.nls_dark_soliton` used the width `sqrt(rho0/2)`; the
  defocusing NLS it documents requires `sqrt(rho0)` (matching its own
  stated healing length `1/sqrt(rho0)`). The old profile was not a
  solution (O(1) PDE residual).
- `physicskit.optics.compute_wigner_function` mirrored the momentum axis:
  a coherent state `|alpha>` peaked at `p = -sqrt(2) Im(alpha)`. Fock and
  other p-symmetric states were unaffected.
- `physicskit.quantum.chapters.perturbation.FloquetDrivenBox.floquet_quasienergies`
  stepped every time slice at `t=0`, so the drive
  `V0 (x - L/2) cos(omega t)` was frozen into a static tilt and the
  "Floquet operator" was not one. It now passes the actual time.
- `physicskit.quantum.chapters.harmonic_spin.HarmonicOscillator.squeezed_vacuum_wavefunction`
  with `phi != 0` put a chirp on the `phi=0` Gaussian (shearing, not
  rotating, the uncertainty ellipse; at `r=0` it wasn't even the vacuum).
  It now returns the exact `S(r e^{2i phi})|0>` wavefunction, with
  `Delta x^2 = (hbar/2m omega)(e^{-2r} cos^2 phi + e^{2r} sin^2 phi)`.
- `physicskit.quantum.chapters.wave_packets.TwinSlit.amplitude`'s
  single-slit envelope was missing a factor `k^2` (dimensionally wrong and
  effectively flat); it is now the Gaussian-aperture far field
  `exp(-(k w sin theta)^2 / 4)`.
- `DoubleWellSimulator.localized_state` / `tunneling_wavefunction` relied
  on the eigensolver's arbitrary eigenvector sign to decide which side is
  "left"; the doublet's relative sign is now fixed explicitly.
- `physicskit.semiclassical.core.propagators.herman_kluk_prefactor` used
  the Gaussian width `gamma` where the standard formula needs `2*gamma`
  for this module's `e^{-gamma x^2}` frozen Gaussians, so Herman-Kluk
  propagation did not conserve the norm even for a harmonic oscillator
  (1.16 or 0.86 instead of 1 at `t=0.9`, depending on `gamma`).
- `physicskit.rmt` Tracy-Widom distributions were tabulated only down to
  `s=-6`, where `F_4` is still ~2e-3, so `tracy_widom_cdf(beta=4)` jumped
  from 0 to 0.002 there. The grid now starts at `-8`; the means and
  variances of `F_1`, `F_2`, `F_4` match the literature to four digits.
- `physicskit.condensed.bhz_hamiltonian` / `bhz_ribbon_hamiltonian` scaled
  the particle-hole term as `-D(2 - cos kx - cos ky)`, half the standard
  Qi-Hughes-Zhang lattice form `-2D(...)` that matches `B`'s convention
  (no effect at the default `D=0`).
- `physicskit.constants.GAS_CONSTANT` is computed as `AVOGADRO * K_B`
  (exact by SI definition) rather than taken from `scipy.constants.R`,
  which older SciPy releases store truncated.

### Changed

These fix wrong signs or values, but change results callers may depend on:

- `physicskit.fields.fdtd_1d` now uses Maxwell's curl signs
  (`dHy/dt = +dEz/dx / mu`, as `fdtd_2d_tmz` already did). Previously the
  returned `Hy` was the negative of the physical field, and a right-moving
  pulse had to be launched with `Hy = +Ez/eta`; it is now
  `Hy = -Ez/eta` (Poynting vector along `+x`).
- `physicskit.fluids.kutta_joukowski_lift` returns the signed lift
  `-rho U Gamma` (along `+y`), consistent with the module's
  counterclockwise-positive `Gamma`; it returned `+rho U Gamma`, the
  opposite of the force from integrating the cylinder's own surface
  pressure. Clockwise circulation (`Gamma < 0`) now gives upward lift.
- `physicskit.fluids.von_karman_vortex_street` alternated circulation
  signs *within* each row, which is not a Karman street (the pattern
  drifted sideways instead of along itself). The upper row is now all
  clockwise (-1) and the lower row all counterclockwise (+1); the street
  translates at the classical `(Gamma/2l) tanh(pi h/l)`.
- `physicskit.fluids.energy_spectrum` shells now sum to the
  domain-averaged kinetic energy, as documented; they were `n**2` times
  larger (the grid-summed total).
- `physicskit.chaos.QuantumBakersMap.hbar` is now the reduced Planck
  constant `1/(2*pi*dim)` rather than `h = 1/dim`. Using `h` as `hbar`
  put coherent states' momentum at `p0/(2*pi)` and made them 2.5x too
  wide; `husimi_function` now takes the true `hbar` with width
  `sqrt(hbar)` (unchanged for `QuantumKickedRotor`).
- `physicskit.particle.charged_track_points` now bends positive charges
  clockwise for `B > 0` along `+z`, as `q v x B` requires; it bent them
  counterclockwise.
- `physicskit.relativity.KerrBlackHole.circular_orbit_conserved_quantities`
  returns `L < 0` for retrograde orbits. It returned `|L|`, which fed back
  into `integrate_equatorial_geodesic` gives an eccentric orbit (r = 12 ->
  26) instead of a circular one.
- `physicskit.fluids.rankine_hugoniot_jump_conditions` gained a
  `gamma=1.4` keyword; the energy residual hardcoded `gamma = 1.4`, so
  shocks from `normal_shock_relations(gamma=...)` with other `gamma`
  showed a spurious residual.
- `physicskit.statphys.LennardJonesGas.h_function` now includes the 2D
  Jacobian, `H = int f(v) ln[f(v) / (2 pi v)] dv`, i.e. Boltzmann's
  `int f ln f d^2v` for an isotropic gas. It computed `int f ln f dv` over
  the speed histogram, which Maxwell-Boltzmann does not minimize at fixed
  energy (a half-Gaussian speed distribution scores lower), contrary to
  its docstring. Returned values shift accordingly (an equilibrium gas
  now gives `-1 - ln(2 pi k_B T / m)`).

### Documentation

- `airy_bouncer_energies`' formula had `alpha^2` where `alpha` belongs in
  the length scale (the code was right).
- `weibel_fastest_growing_mode`'s Returns section described a third value
  (a cutoff wavenumber) that isn't returned; its unused `c` and the
  `anisotropy <= 1` -> `(0.0, 0.0)` behavior are now documented.
- `laughlin_metropolis_sweep` now explains that it draws from Numba's
  internal RNG and how to seed it (`seed_numba_random`); its doctests and
  gallery example previously created an unused `np.random.default_rng`,
  implying a reproducibility they didn't have.
- Documented previously missing or description-less parameters: `seed`
  across the `rmt` ensembles, bare `n`/`rng` entries in `rmt`,
  `SideBySideAnimator`'s `figsize`/`left_title`, and the unused
  `length` (`drift_wave_noise_ic`) and `b` (`landau_susceptibility`)
  parameters.
- Corrected docstrings whose formulas or claims were wrong while the code
  was right: `first_caustic_time` (an upper, not lower, bound);
  `grin_medium` (the `n0` factors come from the rod's entrance/exit
  faces); `SineGordonChain.kink` (static width `sqrt(k)`, not
  `sqrt(k/m)`; `p0` assumes `m=1`); the BHZ topological range
  (`0 < M/B < 8`, not `M/B > 0`); the Harris-sheet field sign;
  `SYKEnsemble` (energies are `2**(q/2)` times Maldacena-Stanford's,
  owing to the `{gamma_a, gamma_b} = 2 delta_ab` normalization);
  `SingleRingTheorem` (a uniform annulus is a special case, not the
  theorem's general radial law); `EARTH_RADIUS_M` (mean, not equatorial,
  radius).
- `langmuir_wave_ic` and its gallery example claimed the velocity kick
  follows a "linear-theory phase relationship" and prevents the Landau
  damping `landau_damping_ic` suffers; the kick just enlarges and
  phase-shifts the same standing wave, and damping is set by `k lambda_D`
  for both.
- `integrated_autocorrelation_time` said samples are independent every
  `2 tau_int` sweeps; with its `tau_int = 1 + 2 sum rho` normalization
  (`tau_int = 1` for uncorrelated data) the spacing is `tau_int`.
- `bec_condensate_fraction` attributed its `1 - (T/T_c)^{3/2}` law to a
  trapped gas; it is the box result (a 3D harmonic trap gives exponent 3).
- `binder_cumulant` claimed `U_4` lies in `[0, 2/3]` for any symmetric
  distribution; heavier-than-Gaussian tails make it negative.
- `Percolation2D` called the site threshold `p_c ~ 0.592746` exact; only
  the bond threshold is.
- The Heisenberg-uncertainty and lifting-cylinder gallery examples were
  updated for the squeezed-state and Kutta-Joukowski fixes above, the
  Maxwell and PML examples for the 1D FDTD sign fix, the von Karman
  example for the corrected vortex signs, and the H-theorem example for
  the `h_function` Jacobian.

## [0.1.1] - 2026-09-18

### Added

- `physicskit.relativity.utils.constants.check_geometrized_mass` and
  `check_geometrized_distance`: heuristic runtime warnings that catch the
  most common `physicskit.relativity` unit mistake -- passing a raw
  physical value (solar masses, Mpc) where a geometrized length is
  required. Wired into `physicskit.relativity.visualizers.wave_plots`,
  where an unconverted `BinaryMerger` silently produced a non-oscillating
  "chirp" animation with no error at all. Deliberately *not* wired into
  `BinaryMerger.__init__` itself, since many legitimate uses (unit tests
  of a formula's mathematical properties) pass small toy numbers with no
  claim of physical realism.
- Non-visualizer test coverage raised from 96.7% to 99.94% (1,597 -> 1,720
  tests), with new tests across `quantum`, `statphys`, `condensed`,
  `optics`, `rmt`, `plasma`, `fluids`, `fields`, and `relativity`.
- `physicskit/py.typed` at the package root, so external type checkers
  (mypy/pyright) recognize the whole package as typed under PEP 561 --
  previously only the nested `physicskit/rmt/py.typed` existed, which had
  no effect outside that one subpackage. Added the `Typing :: Typed`
  classifier to match.
- Docs are now hosted on GitHub Pages (`gh-pages` branch) instead of Read
  the Docs, which was never actually set up (its badge showed "unknown"
  indefinitely). README/`pyproject.toml`/`CITATION.cff` links updated
  accordingly.
- CI now uploads coverage to Codecov on one matrix cell (ubuntu/py3.12);
  README also gained a manually-maintained static coverage badge.

### Fixed

- `physicskit.quantum.chapters.potentials.airy_wavefunction` had a sign
  error in its Airy-function argument (`x/length - a_n` instead of
  `x/length + a_n`), so the returned wavefunction didn't actually satisfy
  the `psi(0)=0` hard-floor boundary condition -- its overlap with the
  correct Numerov ground state was only ~0.39, not ~1. Found while writing
  tests for the coverage push above.
- GitHub links across README/`CITATION.cff`/`CHANGELOG.md`/`pyproject.toml`/
  docs `conf.py` pointed at the nonexistent `physicskit/physicskit` org
  instead of the actual `cpoli/physicskit` repo.
- `pyproject.toml`'s `version` was a separate hardcoded string, already
  drifted from `physicskit/__init__.py`'s `__version__` (docs `conf.py`'s
  `release` was hardcoded to the wrong value, `"1.0.0"`). `pyproject.toml`
  now sources the version dynamically via `[tool.setuptools.dynamic]`, and
  `conf.py` reads it from the installed package's metadata.

## [0.1.0] - 2026-09-09

### Added

Initial public release. 14 physics subpackages, each with model classes,
matplotlib/plotly visualizers, and a test suite verifying results against
closed-form or historically known values:

- `physicskit.astro` — stellar structure, N-body dynamics, orbital
  mechanics, galactic dynamics, stellar convection/dynamo.
- `physicskit.chaos` — chaotic dynamical systems, 2D quantum billiards,
  the quantum kicked rotor.
- `physicskit.classical` — Newtonian, Lagrangian, and Hamiltonian
  mechanics; rigid-body and lattice/chain dynamics.
- `physicskit.condensed` — tight-binding models, topological band theory
  (Chern numbers, edge states), correlated-electron superconductivity.
- `physicskit.fields` — FDTD electrodynamics, KdV/NLS/Sine-Gordon
  solitons, BEC vortex lattices.
- `physicskit.fluids` — potential flow, viscous exact solutions,
  point-vortex dynamics, Kelvin-Helmholtz/Rayleigh-Taylor instabilities,
  compressible shocks, 2D incompressible Navier-Stokes.
- `physicskit.optics` — ray, wave, and Gaussian-beam optics; quantum
  optics.
- `physicskit.particle` — relativistic kinematics, decays, scattering,
  nuclear physics.
- `physicskit.plasma` — single-particle motion, magnetohydrodynamics,
  cold-plasma waves, kinetic (particle-in-cell) theory, magnetic
  reconnection.
- `physicskit.quantum` — wave packets, potentials, hydrogen, entanglement,
  measurement.
- `physicskit.relativity` — numerical general relativity: Schwarzschild
  and Kerr black holes, gravitational lensing, gravitational-wave
  inspiral-merger-ringdown waveforms, cosmology, neutron stars.
- `physicskit.rmt` — random matrix theory, organized around Dyson's
  threefold way.
- `physicskit.semiclassical` — WKB/EBK quantization, semiclassical
  propagators, the Gutzwiller trace formula, quantum scarring.
- `physicskit.statphys` — lattice models (Ising/Potts/XY), molecular
  dynamics, criticality, disordered systems (spin glasses).

Extensive Sphinx documentation, including a per-subpackage chronology of
the field's foundational breakthroughs (`docs/source/history/`) linked to
the corresponding implementation.

[Unreleased]: https://github.com/cpoli/physicskit/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/cpoli/physicskit/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/cpoli/physicskit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/cpoli/physicskit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/cpoli/physicskit/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/cpoli/physicskit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/cpoli/physicskit/releases/tag/v0.1.0
