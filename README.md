# physicskit

| | |
|:--|:-:|
| Package | [![PyPI version](https://badgen.net/pypi/v/physicskit)](https://pypi.org/project/physicskit/) [![conda-forge](https://badgen.net/badge/conda-forge/physicskit/green)](https://anaconda.org/conda-forge/physicskit) [![Python versions](https://badgen.net/pypi/python/physicskit)](https://pypi.org/project/physicskit/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23909506.svg)](https://doi.org/10.5281/zenodo.23909506) |
| Quality | [![License](https://badgen.net/github/license/cpoli/physicskit)](https://github.com/cpoli/physicskit/blob/main/LICENSE) [![CI](https://github.com/cpoli/physicskit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cpoli/physicskit/actions/workflows/ci.yml) [![Coverage](https://codecov.io/gh/cpoli/physicskit/branch/main/graph/badge.svg)](https://codecov.io/gh/cpoli/physicskit) |
| Documentation | [![Docs](https://badgen.net/badge/docs/cpoli.github.io%2Fphysicskit/blue)](https://cpoli.github.io/physicskit/) |
| Code style | [![Ruff](https://badgen.net/badge/code%20style/ruff/purple)](https://github.com/astral-sh/ruff) |
| Downloads | [![Downloads](https://static.pepy.tech/badge/physicskit)](https://pepy.tech/project/physicskit) [![Downloads/Month](https://static.pepy.tech/badge/physicskit/month)](https://pepy.tech/project/physicskit) |
| Community | [![GitHub Stars](https://badgen.net/github/stars/cpoli/physicskit)](https://github.com/cpoli/physicskit) [![GitHub Forks](https://badgen.net/github/forks/cpoli/physicskit)](https://github.com/cpoli/physicskit) [![Contributors](https://badgen.net/github/contributors/cpoli/physicskit)](https://github.com/cpoli/physicskit/graphs/contributors) [![Last Commit](https://badgen.net/github/last-commit/cpoli/physicskit/main)](https://github.com/cpoli/physicskit/commits/main) |

**Watch the laws of physics play out.**
physicskit is a Python toolkit for learning and teaching computational
physics, spanning the field end to end: the quantum mechanics of a single
hydrogen atom, the numerical relativity of colliding black holes, turbulent
fluid instabilities, topological insulators, magnetically confined plasmas,
and chaotic quantum billiards. Every simulation keeps its full trajectory,
every domain ships plotting and animation helpers, and each domain's docs
walk through the field's breakthroughs in historical order, each one linked
to runnable code that reproduces it.

![A ray-traced black hole shadow, the Hofstadter butterfly, and Kelvin-Helmholtz roll-up, all drawn with physicskit](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_hero.png)

- **For students:** send a wave packet through a double slit, watch edge
  states cross a topological band gap, trace light around a black hole,
  all in a few lines each.
- **For instructors:** 15 domains, one consistent API, and nearly 400
  gallery examples, each downloadable as a Python script or Jupyter
  notebook, ready to hand out as course material.
- **Built on numpy/scipy:** library routines under the hood, numba-compiled
  inner loops where the physics is time-stepped, and algorithms hand-rolled
  only where the steps themselves are what you're learning (see
  [Design](#design)).

For tight-binding models beyond `physicskit.condensed` -- arbitrary
finite lattices, ribbons and defects, non-Hermitian bands, Landauer
transport, and the kernel polynomial method for very large samples --
see the dedicated package [tbkit](https://github.com/cpoli/tbkit).

## Install

```bash
pip install physicskit
# or
conda install -c conda-forge physicskit
```

Then `import physicskit as pk`. Runtime dependencies are numpy, scipy,
matplotlib, [numba](https://numba.pydata.org/) (which compiles the shared
integrators and the time-stepping loops of `chaos`, `classical`, `fluids`,
`plasma`, `relativity`, and `statphys`), plotly, sympy, and tqdm. The
interactive 3D viewer in `physicskit.chaos.visualizers.viewer3d`
additionally needs `pip install pyvista` (or `conda install -c conda-forge pyvista`).

For development: `pip install -e ".[dev]"` (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Quick start

```python
import numpy as np
import matplotlib.pyplot as plt
import physicskit as pk

# The Haldane model's two bands carry Chern numbers +1 and -1...
H = lambda k1, k2: pk.condensed.haldane_model(k1, k2, phi=np.pi / 2)
print(pk.condensed.compute_chern_number(H, grid_size=30))  # [1, -1]

# ...so a finite ribbon has chiral edge states crossing the bulk gap
bulk = pk.condensed.haldane_lattice_hamiltonian(t2=0.2, phi=np.pi / 2)
ribbon = pk.condensed.build_ribbon(bulk, open_direction=1, n_cells=20)
k = np.linspace(0, 2 * np.pi, 200)
plt.plot(k, [np.linalg.eigvalsh(ribbon([kk])) for kk in k], color="C0", lw=0.8)
```

Every subpackage below links to its worked examples, or browse the docs
at <https://cpoli.github.io/physicskit/>.

## Subpackages

Domain subpackages, each with runnable examples linked below:

- [`physicskit.astro`](https://cpoli.github.io/physicskit/api/gallery/astro/) -- stellar structure (Lane-Emden polytropes, Tolman-Oppenheimer-Volkoff, the Chandrasekhar limit), N-body dynamics with symplectic integrators (including the figure-eight choreography), Keplerian orbital mechanics and Hohmann transfers, galactic rotation curves and NFW dark-matter halos, Zel'dovich cosmic-web formation (`numpy.fft`), and stellar convection with an alpha-omega magnetic dynamo.

  ![The figure-eight three-body choreography, Lane-Emden polytropes, and a flat galactic rotation curve](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_astro.png)

- [`physicskit.chaos`](https://cpoli.github.io/physicskit/api/gallery/chaos/) -- chaotic dynamical systems: continuous flows (Lorenz, Rössler, Duffing, Chua, double and magnetic pendulums), discrete maps (logistic, Hénon, standard, baker's, Smale horseshoe), classical billiards (circle, ellipse, stadium, Sinai), Lyapunov spectra by Benettin's QR method, fractal dimensions and recurrence analysis, quasiperiodicity and mode locking (the circle map, Arnold tongues, the devil's staircase), synchronized chaos and OGY control, and 2D quantum billiards and kicked rotors (numba-compiled flows and maps; quantum billiard eigenstates via `scipy.sparse.linalg.eigsh`).

  ![A chaotic trajectory in the Bunimovich stadium, the Lorenz attractor, and the standard map](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_chaos.png)

- [`physicskit.classical`](https://cpoli.github.io/physicskit/api/gallery/classical/) -- classical mechanics: Newtonian, Lagrangian (with a symbolic equations-of-motion engine), Hamiltonian, lattice, and rigid-body dynamics -- the driven damped oscillator and its resonance, the brachistochrone, the FPUT recurrence, Hénon-Heiles and KAM tori, the double and elastic pendulums, the Foucault pendulum, and the Dzhanibekov effect, Euler's disk, and the rattleback (numba-compiled symplectic and implicit-midpoint integrators).

  ![The FPUT recurrence, a Hénon-Heiles Poincaré section, and the Dzhanibekov effect](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_classical.png)

- [`physicskit.condensed`](https://cpoli.github.io/physicskit/api/gallery/condensed/) -- tight-binding models (Bloch bands, Slater-Koster, Peierls substitution and the Hofstadter butterfly), topological band theory (Chern numbers, Zak phase, Z2 invariants, the tenfold way, SSH/Haldane/Kane-Mele/Kitaev/Weyl edge and surface states), Anderson localization, Landau levels and the quantum Hall effects, correlated electrons (BCS, Hubbard, Ginzburg-Landau), exact diagonalization of quantum spin chains (Bethe ansatz, transverse-field Ising, entanglement scaling), phonons and the Debye heat capacity, the Kronig-Penney model and nearly free electrons, semiconductors and the p-n junction, dia-, para- and ferromagnetism with magnons, the Josephson effect and the SQUID, and Drude/Boltzmann transport (diagonalization via `numpy.linalg.eigh`).

  ![The Hofstadter butterfly, Haldane ribbon edge states, and SSH zero modes](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_condensed.png)

- [`physicskit.fields`](https://cpoli.github.io/physicskit/api/gallery/fields/) -- electrostatics (Poisson solvers, the method of images, multipole expansions) and Biot-Savart magnetostatics, Faraday induction and mutual inductance, Liénard-Wiechert radiation and the Larmor formula, dielectrics and magnetized bodies, FDTD electrodynamics on the Yee grid with perfectly matched layers, KdV/NLS/Sine-Gordon solitons (split-step spectral methods via `numpy.fft`), and Gross-Pitaevskii Bose-Einstein condensates with quantized vortices and vortex lattices.

  ![KdV soliton fission, FDTD dipole radiation, and a BEC vortex-antivortex pair](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_fields.png)

- [`physicskit.fluids`](https://cpoli.github.io/physicskit/api/gallery/fluids/) -- potential flow (sources, doublets, Kutta-Joukowski lift), viscous exact solutions (Couette, Poiseuille, Blasius, Stokes drag), point-vortex dynamics and the von Kármán street, Kelvin-Helmholtz, Rayleigh-Taylor and Taylor-Couette instabilities, capillary-gravity water waves and the Kelvin wake, compressible shocks (the Sod shock tube), the 2D incompressible Navier-Stokes solver underlying them (pseudo-spectral via `numpy.fft`, numba-compiled vortex kernels), linear continuum mechanics (heat equation, acoustics, 2D elasticity), and a D2Q9 lattice Boltzmann solver.

  ![Kelvin-Helmholtz roll-up, a von Kármán vortex street, and flow past a spinning cylinder](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_fluids.png)

- [`physicskit.nuclear`](https://cpoli.github.io/physicskit/api/gallery/nuclear/) -- radioactive decay laws and Bateman chains, alpha decay and the Geiger-Nuttall law, Weisskopf gamma-ray estimates and the Mössbauer recoil-free fraction, the semi-empirical mass formula and the shell model, Yukawa's meson range and the Bethe-Peierls deuteron, Rutherford scattering, Breit-Wigner resonances, liquid-drop fission and the Bohr-Wheeler barrier, and Bethe stopping power with the Bragg peak.

- [`physicskit.optics`](https://cpoli.github.io/physicskit/api/gallery/optics/) -- ray optics and ABCD matrices, Fresnel/Fraunhofer wave optics (`numpy.fft`), Gaussian and Laguerre-Gauss beams (`scipy.special`), and quantum optics (coherent and squeezed states, photon statistics, the Jaynes-Cummings model, Wigner functions), and lasers (rate equations and Maxwell-Bloch dynamics).

  ![Young's double-slit fringes, a Laguerre-Gauss vortex beam, and the Wigner function of a Fock state](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_optics.png)

- [`physicskit.particle`](https://cpoli.github.io/physicskit/api/gallery/particle/) -- relativistic kinematics (four-vectors, boosts, Mandelstam variables), particle decays and scattering, detector signatures and resonance searches (from the J/psi to the Higgs), weak interactions and neutrino oscillations, the Eightfold Way and the constituent quark model, and U(1) lattice gauge theory with Wilson loops.

  ![A Higgs diphoton bump, the semi-empirical mass formula, and the Rutherford cross section](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_particle.png)

- [`physicskit.plasma`](https://cpoli.github.io/physicskit/api/gallery/plasma/) -- Boris-pusher single-particle motion, guiding-center drifts and magnetic mirrors, Grad-Shafranov MHD equilibrium, magnetic reconnection, cold-plasma wave dispersion and the CMA diagram, particle-in-cell Vlasov-Poisson kinetics (Landau damping, two-stream and Weibel instabilities), and Hasegawa-Mima drift-wave turbulence (numba-compiled particle pushers, spectral field solves via `numpy.fft`).

  ![The two-stream instability's phase-space vortex, Grad-Shafranov flux surfaces, and a magnetic-mirror orbit](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_plasma.png)

- [`physicskit.quantum`](https://cpoli.github.io/physicskit/api/gallery/quantum/) -- quantum mechanics: wave packets (split-operator propagation via `numpy.fft`), potentials and tunneling (matrix Numerov and sparse eigensolvers via `scipy.sparse.linalg.eigsh`), hydrogen and angular momentum (Clebsch-Gordan coupling, the 21 cm hyperfine line), Landau-Zener transitions and the Berry phase, entanglement and Bell inequalities, measurement (Born rule, Stern-Gerlach, the double slit), perturbation and Floquet theory, open systems (Lindblad, quantum trajectories), the Dirac and Klein-Gordon equations, Born and partial-wave scattering, and Hartree-Fock.

  ![A wave packet through a double slit, barrier transmission resonances, and hydrogen radial densities](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_quantum.png)

- [`physicskit.relativity`](https://cpoli.github.io/physicskit/api/gallery/relativity/) -- special relativity (Lorentz transformations, Minkowski diagrams, the Doppler shift and aberration) and numerical general relativity: Schwarzschild and Kerr geodesics (numba-compiled), ray-traced black hole shadows, gravitational lensing, gravitational waves from binary inspiral to merger and ringdown, neutron stars (TOV), FLRW cosmology, and a numerical curvature engine validated against Einstein's vacuum field equations, with ADM initial data.

  ![Light bending around a black hole, a ray-traced shadow, and the GW150914 chirp](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_relativity.png)

- [`physicskit.rmt`](https://cpoli.github.io/physicskit/api/gallery/rmt/) -- random matrix theory, organized around Dyson's threefold way: Gaussian, circular, Ginibre, Wishart, and Bogoliubov-de Gennes ensembles, with each classic law (semicircle, Wigner surmise, Tracy-Widom, Marchenko-Pastur, circular law, the spectral form factor's ramp and plateau, ...) validated against its closed form (`numpy.linalg` eigensolvers, `scipy.stats` Kolmogorov-Smirnov tests).

  ![Wigner's semicircle law, level-spacing distributions for the three ensembles, and Ginibre's circular law](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_rmt.png)

- [`physicskit.semiclassical`](https://cpoli.github.io/physicskit/api/gallery/semiclassical/) -- WKB/EBK quantization and Maslov indices, Van Vleck/Herman-Kluk semiclassical propagators, Feynman's path integral and its classical limit, the Gutzwiller and Berry-Tabor trace formulas, and quantum scarring.

  ![A quantum scar in the stadium, the Gutzwiller trace formula, and a Feynman phasor spiral](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_semiclassical.png)

- [`physicskit.statphys`](https://cpoli.github.io/physicskit/api/gallery/statphys/) -- statistical mechanics: Ising, Potts, and XY lattice models (numba-compiled Metropolis and Wolff cluster updates), molecular dynamics, criticality and the renormalization group, percolation, self-organized criticality, KPZ growth, spin glasses, Lee-Yang zeros, nonequilibrium work relations, Langevin/Brownian dynamics, the Ornstein-Uhlenbeck process, and a 1D Fokker-Planck solver.

  ![The 2D Ising model at criticality, percolation clusters, and Lee-Yang zeros](https://raw.githubusercontent.com/cpoli/physicskit/main/docs/source/_static/images/readme_statphys.png)

Shared infrastructure, used across the subpackages above rather than
standalone toolkits:

- `physicskit.constants` -- SI physical constants shared across subpackages, plus a few well-defined unit conversions (energy/temperature, eV/joules, gravitational G=1 unit systems).
- `physicskit.integrators` -- shared numerical ODE integrators (RK4, leapfrog, Yoshida4, adaptive Dormand-Prince) and SDE integrators (Euler-Maruyama, Milstein, BAOAB Langevin) used across the other subpackages.
- `physicskit.units` -- explicit natural-unit systems (G=1, G=c=1, hbar=1, k_B=1, or any combination) with user-chosen scales, SI conversion, and optional pint interop.
- `physicskit.results` / `physicskit.io` -- a shared, unit-aware `Result` container with adapters for existing subpackage outputs, saved to `.npz` or HDF5.

## Design

physicskit calls `numpy`/`scipy` directly for anything they already
implement (FFTs, dense and sparse eigensolvers, quadrature, special
functions, statistical tests), and hand-rolls an algorithm only where the
algorithm's own steps are the pedagogical subject (symplectic and Boris
integrators, particle-in-cell, FDTD, Metropolis and Wolff updates,
geodesic ray tracing) or where no `numpy`/`scipy` equivalent exists (e.g.
topological invariants, billiard maps). Time-stepped inner loops are
numba-compiled, and the ODE integrators are shared across domains. Each
subpackage computes in its field's natural units (`astro`: G = 1;
`relativity`: G = c = 1; `quantum`: ħ = 1; `statphys`: k_B = 1), while
`physicskit.constants` holds the SI values.

## Test

Tests live alongside each subpackage, at `physicskit/<name>/tests/`.

```bash
pytest -n auto --dist worksteal                     # everything
pytest physicskit/rmt/tests                         # a single subpackage

# docstring examples, across every subpackage (pyvista's 3D viewer is
# optional and skipped rather than installed as a hard test dependency):
MPLBACKEND=Agg pytest -n auto --dist worksteal --doctest-modules physicskit \
    --ignore-glob="*/tests/*" \
    --ignore=physicskit/chaos/visualizers/viewer3d.py
```

Both commands, plus `ruff check`/`ruff format --check`, run in CI on
every PR (`.github/workflows/ci.yml`) across Python 3.10-3.15, for the tests
that the PR affects, as does `mypy` on the whole package. Every test runs
nightly and before a release, on Linux and macOS. See [CONTRIBUTING.md](CONTRIBUTING.md) before
opening a PR.

Performance benchmarks for the shared integrators and three representative
solvers live in [`benchmarks/`](benchmarks/README.md):

```bash
pip install -e ".[bench]"
pytest benchmarks
```

### Coverage

```bash
MPLBACKEND=Agg pytest -q -n auto --dist worksteal --cov=physicskit --cov-report=term
```

CI measures coverage on every push and PR and uploads it to
[Codecov](https://codecov.io/gh/cpoli/physicskit), which drives the badge
above; the per-file table is also written to each CI run's job summary.
Modules outside `visualizers/` aim for full line coverage. `visualizers/`
modules are smoke-tested only (correct return type/shape, or that
`anim.save()` succeeds) rather than covered line-by-line, per the testing
convention in [CLAUDE.md](CLAUDE.md), so subpackages with large visualizer
modules (`chaos`, `quantum`, `statphys`) report lower overall numbers.
`@njit`-compiled lines are excluded from coverage entirely
(`pyproject.toml`, `[tool.coverage.report]`) since `coverage.py` cannot
trace into numba-compiled native code.

## Docs

Built docs are hosted at <https://cpoli.github.io/physicskit/>, served from
the `gh-pages` branch. CI no longer builds or deploys them, so the hosted
pages change only when someone pushes a local build to `gh-pages`. To build
locally:

```bash
pip install -e ".[docs]"
cd docs && make html
```

See `docs/source/history/` for a chronology of each field's foundational
breakthroughs, linked to the corresponding implementation at each step.
The README figures are regenerated with `python docs/make_readme_figure.py`
and `python docs/make_readme_subpackage_figures.py`.

Long-form tutorials, including a "Units and conventions" guide to each
subpackage's natural units, are in `docs/source/tutorials/`.

## Related toolkits

physicskit belongs to a family of Python toolkits for learning and teaching,
built the same way:

- [blockchainkit](https://github.com/cpoli/blockchainkit) -- cryptography, consensus and blockchain systems
- [chemistrykit](https://github.com/cpoli/chemistrykit) -- computational chemistry
- [cybersecuritykit](https://github.com/cpoli/cybersecuritykit) -- cybersecurity
- [earthsciencekit](https://github.com/cpoli/earthsciencekit) -- Earth-system science
- [engineeringkit](https://github.com/cpoli/engineeringkit) -- computational engineering
- [financialkit](https://github.com/cpoli/financialkit) -- quantitative finance
- [generativeaikit](https://github.com/cpoli/generativeaikit) -- language models and generative AI
- [mathematicskit](https://github.com/cpoli/mathematicskit) -- computational mathematics
- [tbkit](https://github.com/cpoli/tbkit) -- tight-binding models, band topology and quantum transport

## Citation

If you use physicskit in your research, please cite it — see
[CITATION.cff](CITATION.cff).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please note that this project
follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

## License

MIT -- see [LICENSE](LICENSE).
