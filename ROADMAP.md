# Roadmap

What physicskit does not do yet. physicskit is a teaching toolkit, so the
measure is not feature parity with research codes (QuTiP, PlasmaPy,
EinsteinPy, Dedalus) but whether each domain covers the canonical topics
of a course in that field, tells their history, and checks that every
example still shows the right physics.

Coverage is already broad: 15 domains, over 300 breakthroughs in
`docs/source/history/`, 448 gallery examples, and 20 tutorials. The list
has two parts. Items 3 to 10 are release, CI, tutorial and docs work.
Items 16, 18, 19 and 25 to 29 are physics. On 2026-11-15 each domain
was compared with the table of contents of its course textbook, and the
chapters that have something to compute and no code became items 12 to
24. On 2026-11-22 that comparison was published, one page per domain, in
`docs/source/coverage/` (former item 9), and the chapters it still found
missing became items 25 to 29. Every topic in the ones still open was
searched for in `physicskit/`, `examples/`, the history pages and the
sibling kits on 2026-11-22, and none exists yet. Finished items,
including 9, 11 to 15, 17 and 20 to 24, are in
[ROADMAP_DONE.md](ROADMAP_DONE.md).

**Priority.** Items keep their numbers, because other notes cite them,
so a number is a rank only inside the physics part. There, items 13 to 19 and 25 to 29
fill textbook chapters that have no code at all, and the first bullet of
each is the one a lecturer would miss first.
Three candidate new domains follow item 29 and are not scheduled.

Each item lists why it matters, the current state, a sketch of the
approach, and when it counts as done. Each one can be taken on by itself,
in its own prompt, and in items 16 to 29 each bullet is one prompt. Items
4, 5 and 6 all edit `.github/workflows/`, so they should not run in
parallel. The bullets of one physics item edit the same `__init__.py` and
history page, so they should not run in parallel either. Items marked **Needs the maintainer**
include a step in a PyPI, Zenodo or journal account that only the
maintainer can do. The project conventions apply to all of them:
NumPy-style docstrings with doctests, a cited source formula, closed-form
tests, and, for each new breakthrough, a history entry with its own
gallery example(s), titled after it and linked from no other entry.

The dates, attributions and reference values in items 13 to 29 were
written from memory. A `[check]` marks the ones that are least certain.
The session that implements a bullet checks all of them against the
primary source, and the marked ones first.

## 3. 0.4.1 on conda-forge

**Why.** 0.4.1 is on PyPI, has a GitHub Release and its own Zenodo
version DOI (`10.5281/zenodo.23909506`, in `CITATION.cff` and on the
README badge), but the conda-forge feedstock is still at 0.4.0. The
feedstock had no open PR when the tag was pushed (2026-11-03).

**Approach.** **Needs the maintainer:** merge the regro-cf-autotick-bot
PR on `conda-forge/physicskit-feedstock` that bumps the recipe to 0.4.1
once it opens and its CI passes. Check the new sdist's dependencies
against the recipe (the `docs` and `test` extras changed, the runtime
dependencies did not).

**Done when.** `conda install -c conda-forge physicskit` installs 0.4.1.

## 4. The paper

**Why.** `paper/` (a SciPost manuscript with validation against QuTiP,
Astropy and SciPy, benchmarks, and figures) is committed, but nothing
checks that it still runs against the code it describes. It also has an
open `TODO` (acknowledgements, funding).

**Approach.** Add a workflow that runs `paper/validation/run_all.py` on
changes to `paper/**` or `physicskit/**` (QuTiP and Astropy installed
from `paper/environment.yml`). Record in the manuscript the release it
describes, with that release's version DOI. **Needs the maintainer:**
write the acknowledgements and submit.

**Done when.** The validation runs in CI, and the manuscript cites a
tagged release.

## 5. Test Windows and the minimum dependency versions

**Why.** Many students use Windows, and CI only runs on Linux and macOS.
`pyproject.toml` promises `numpy>=1.24`, `scipy>=1.10` and `numba>=0.58`,
but CI only installs the latest versions, so those lower bounds have
never been tested.

**Approach.** Add `windows-latest` on one Python version. Add a job that
installs the oldest versions allowed (`uv pip install --resolution
lowest-direct`) on Python 3.10. Fix what fails, or raise the lower
bounds to what actually works.

**Done when.** Both jobs pass and block merging.

## 6. Benchmarks that catch regressions

**Why.** `benchmarks.yml` uploads `benchmark.json` on every push, but
nothing ever reads it, so a slowdown goes unnoticed.

**Approach.** Store the results from `main`, for example with
`benchmark-action/github-action-benchmark` on a `gh-pages` subpath, and
compare each PR against them. Warn above a 1.5x slowdown and fail above
3x. Shared runners are noisy, so keep the thresholds loose.

**Done when.** A PR that doubles the time of a benchmark gets a comment
or a failing check.

## 7. A tutorial for `classical`

**Why.** `classical` is the first course of every physics degree, but no
tutorial is about it. It only appears in `units_and_conventions.rst`.

**Approach.** Write one tutorial in `docs/source/tutorials/`: from a
Lagrangian to `integrate()`, energy conservation with symplectic and
non-symplectic integrators, and normal modes. Use existing
`physicskit.classical` systems only. Each step asserts its result.

**Done when.** The tutorial is linked from `tutorials/index.rst` and
builds without errors.

## 8. A tutorial for `quantum`

**Why.** `quantum` has the largest history page (38 entries), but its
only tutorial is the Gutzwiller one, which is semiclassical.

**Approach.** Write one tutorial that goes from bound states in a well,
to time evolution of a wavepacket, to a small `QuantumCircuit`. Use
existing API only, and assert each result.

**Done when.** As in item 7.

## 10. Run the examples in the browser

**Why.** A teaching gallery that students can only run after installing
numba locally loses most of them at the first step.

**Approach.** Turn on sphinx-gallery's JupyterLite or Binder buttons.
numba does not run under Pyodide, so Binder, with an environment built
from `pyproject.toml`, is probably the only option. Check one example
from each domain before switching it on everywhere.

**Done when.** Every example page has a working "launch" button.

## 16. Collisional and bounded plasmas

**Why.** Apart from `plasma/collisions.py` (Chen's chapter 5, done; see
ROADMAP_DONE.md), every model in `plasma` is unbounded. The sheath
sections of Chen's chapter 8 have no code, and a book titled *... and
Controlled Fusion* is matched by a domain that cannot evaluate the Lawson criterion. The
contents, sections included, were read online for the coverage map:
the sheaths are sections 8.2 and 8.11.

**Approach.** One prompt per bullet.
- **Sheaths and probes** (chapter 8). New `plasma/sheaths.py`, with
  `T_e` in eV and `m_i` in kg (default the proton mass), as in
  `collisions.py`; terms as defined in `GLOSSARY.md`:
  - `bohm_speed` `= sqrt(k T_e / m_i)`.
  - `floating_potential(T_e, m_i, include_presheath=False)`
    `= -(k T_e / (2 e)) ln(m_i / (2 pi m_e))`, Chen's form, measured
    from the sheath edge; `include_presheath=True` adds the presheath
    drop of `-0.5 k T_e / e`, so the result is measured from the
    plasma potential. The docstring states the reference point.
  - `child_langmuir_current_density(V, d, m=m_e)`
    `= (4 eps0 / 9) sqrt(2 e / m) V^(3/2) / d^2`, in A/m^2 (it is a
    density, so the name says so).
  - `sheath_sagdeev_potential(chi, M)`: the right-hand side of the
    first integral of the Bohm sheath equation, in normalized units
    `chi = -e phi / k T_e`, `xi = x / lambda_D`, with Mach number `M`.
  - `sheath_potential_profile(M, ...)`: `chi(xi)` from quadrature of
    that first integral; raises `ValueError` for `M < 1`.
  - `langmuir_probe_current(V, n, T_e, m_i, area, V_plasma)`: a planar
    probe with a thin sheath. It gives ion saturation from the Bohm
    flux, a Boltzmann electron current below `V_plasma` and electron
    saturation above it. No fitting API: the `T_e` fit is done in the
    test and the example.

  *Done when:* `sheath_sagdeev_potential` is negative near `chi = 0`
  for `M < 1` and positive for `M >= 1`, and `sheath_potential_profile`
  is monotonic for `M >= 1` and raises for `M < 1`; the floating
  potential of hydrogen is `-2.84 k T_e / e` (`-3.34` with the
  presheath); the space-charge current density scales as `V^(3/2)`; and
  the slope of `ln(I_e)` against `V` in the retarding region returns
  `T_e`. *History* (three entries, each with its own example in a new
  `examples/plasma/sheaths/`): 1911 to 1913, the Child-Langmuir law
  (`plot_01_child_langmuir_law.py`); 1926, Mott-Smith and Langmuir's
  probe theory (`plot_02_langmuir_probe.py`); 1949, Bohm's sheath
  criterion (`plot_03_bohm_sheath_criterion.py`: the Sagdeev curves on
  either side of `M = 1`, the profile and the floating potential). This
  entry is separate from the existing 1949 Bohm diffusion entry. Update
  the chapter 8 row of `docs/source/coverage/plasma.rst`.
- **The Lawson criterion**. New `plasma/fusion.py`, D-T only, with `T`
  in keV (the Bosch-Hale fit's own unit, and the only keV module in
  `plasma`; the docstrings say so) and reactivity in m^3/s; terms as
  defined in `GLOSSARY.md`:
  - `dt_reactivity(T)` from the Bosch-Hale fit (1992).
  - `bremsstrahlung_power_density(n_e, T, Z_eff=1)` from the NRL
    formulary.
  - `lawson_n_tau(T, efficiency=1/3)`: Lawson's 1957 breakeven
    `n tau_E`, with fusion and loss power recovered at the given
    efficiency.
  - `ignition_triple_product(T, bremsstrahlung=True)`: the `n T tau_E`
    at which alpha heating balances the losses.

  They are kept apart because the Lawson criterion and the ignition
  triple product are different conditions. *Done when:* the D-T
  reactivity at 10 keV is 1.1e-22 m^3/s `[check]`; with
  `bremsstrahlung=False` the ignition triple product has its minimum,
  about 3e21 keV s m^-3, near 14 keV `[check]`; with
  `bremsstrahlung=True` it lies above that curve everywhere and
  diverges at the ideal ignition temperature, about 4 to 5 keV
  `[check]`; and `lawson_n_tau` is about 1e20 s m^-3 at its minimum
  `[check]`. *History:* 1955 to 1957, Lawson, with its own example
  `examples/plasma/fusion/plot_01_lawson_criterion.py` (`n tau_E`
  against `T`, the ignition curve and the D-T reactivity). Update the
  chapter 10 row of `docs/source/coverage/plasma.rst`.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 18. Stars as they are observed

**Why.** `astro` has orbits, stellar structure and galactic dynamics,
but not the chapters of Carroll and Ostlie that connect a stellar model
to a measurement: binary systems and exoplanets (chapter 7), the
classification of stellar spectra (chapter 8) and stellar pulsation
(chapter 14). The chapter numbers were checked against the publisher's
contents for the coverage map.

**Approach.** One prompt per bullet.
- **The Saha equation and the spectral sequence** (chapter 8). New
  `astro/stellar_spectra.py`: `boltzmann_excitation_ratio`,
  `saha_ionization_fraction(T, P_e, chi)` and `balmer_line_strength`,
  the fraction of all hydrogen in the `n = 2` level. *Done when:*
  hydrogen at an electron pressure of 20 N/m^2 is half ionized at about
  9600 K and the `n = 2` fraction peaks near 9900 K, the worked example
  of Carroll and Ostlie `[check]`. *History:* 1920, Saha; 1925, Payne.
- **Binary stars and exoplanets** (chapter 7). New `astro/binaries.py`
  on top of `orbital_mechanics`: `radial_velocity_curve(P, e, omega,
  K)`, `mass_function`, `transit_depth`, `transit_duration`, and a
  transit light curve that reuses `eddington_limb_darkening`. *Done
  when:* the Sun's reflex speed is 0.089 m/s for the Earth and 12.5 m/s
  for Jupiter, Jupiter's transit is 1.0% deep, and 51 Pegasi b
  (`K = 56 m/s`, `P = 4.23 d`) comes out at 0.47 Jupiter masses
  `[check]`. *History:* 1995, Mayor and Queloz; 2000, the first transit
  (Charbonneau and others; Henry and others).
- **Stellar pulsation** (chapter 14). New `astro/pulsation.py`: the
  linear adiabatic radial modes of a `PolytropicStar` as an eigenvalue
  problem, `period_mean_density` and `leavitt_law`. *Done when:* a
  uniform star has `omega^2 = (3 gamma - 4) G M / R^3`, every star is
  unstable below `gamma = 4/3`, and the fundamental mode of the `n = 3`
  polytrope matches the tabulated eigenvalue `[check]`. *History:*
  1912, Leavitt's period-luminosity relation; 1918, Eddington's
  pulsation theory.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 19. The hot Big Bang and black-hole thermodynamics

**Why.** `FLRWCosmology` covers Ryden's chapters 4 to 6 (dynamics, model
universes, distances). Her chapters 8 (the cosmic microwave background)
and 9 (nucleosynthesis) have no code. Black-hole thermodynamics, which
Carroll's *Spacetime and Geometry* treats with the black-hole chapters
(from memory), appears only as the area theorem behind
`KerrBlackHole.irreducible_mass`.

**Approach.** One prompt per bullet.
- **Recombination and the microwave background** (Ryden, chapter 8).
  New `relativity/chapters/thermal_history.py`:
  `saha_ionization_fraction(z, eta)`, `peebles_recombination` (the
  three-level atom as an ODE), `photon_decoupling_redshift` and the
  Planck spectrum at `T0 (1 + z)`. *Done when:* the Saha fraction is
  1/2 at `z = 1380` (3760 K) for `eta = 6.1e-10` `[check]`, decoupling
  falls near `z = 1090`, and `T0 = 2.7255 K` gives 411 photons per
  cm^3. *History:* 1965, Penzias and Wilson; 1968, Peebles's
  recombination (with Zel'dovich, Kurt and Sunyaev) `[check]`.
- **Big Bang nucleosynthesis** (Ryden, chapter 9). Same module:
  `neutron_freeze_out` and `helium_mass_fraction(eta)`. *Done when:*
  the neutron-to-proton ratio freezes near 1/5 at about 0.8 MeV, decays
  to about 1/7 before deuterium forms, and gives `Y_p = 0.25` against
  the observed 0.245 `[check]`. *History:* 1948, Alpher, Bethe and
  Gamow.
- **Hawking radiation**. Methods on `SchwarzschildBlackHole` and
  `KerrBlackHole`: `hawking_temperature` `= hbar c^3 / (8 pi G M k_B)`,
  `bekenstein_hawking_entropy` `= k_B c^3 A / (4 G hbar)` and
  `evaporation_time` `= 5120 pi G^2 M^3 / (hbar c^4)`. *Done when:* one
  solar mass gives 6.17e-8 K and 2.1e67 years, the Kerr entropy is
  `4 pi M_irr^2` in geometric units, and `dM = T dS + Omega dJ` holds
  numerically. *History:* 1973, Bekenstein; 1974, Hawking.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 25. Optical and dielectric response of solids

**Why.** The coverage map (`docs/source/coverage/condensed.rst`) shows
Kittel's chapters 14 to 17 with no code: plasmons, polaritons and
polarons (14), optical processes and excitons (15), dielectrics and
ferroelectrics (16) and surface physics (17). The local field and the
Clausius-Mossotti relation are already in `fields.matter`.

**Approach.** One prompt per bullet, in `condensed`.
- **Plasmons and polaritons** (chapter 14). `plasma_frequency`,
  `drude_dielectric(omega, omega_p, tau)`, `phonon_polariton_branches`
  and `lyddane_sachs_teller`. *Done when:* the bulk plasmon of sodium
  is near 5.9 eV `[check]`, the polariton gap runs from `omega_T` to
  `omega_L`, and `omega_L^2 / omega_T^2 = eps(0) / eps(inf)` holds for
  the Lorentz-oscillator dielectric. *History:* 1941, Lyddane, Sachs
  and Teller; 1951, Huang; 1952 to 1953, Pines and Bohm.
- **Kramers-Kronig and excitons** (chapter 15). `kramers_kronig`
  (numerical Hilbert transform) and `wannier_exciton_levels`. *Done
  when:* the transform of a Lorentz-oscillator `eps''` returns its
  `eps'` to 1e-3, and the exciton series is the hydrogen series scaled
  by `mu / (m eps^2)`. *History:* 1926 to 1927, Kramers and Kronig;
  1937, Wannier.
- **Ferroelectrics** (chapter 16). Landau-Devonshire free energy on top
  of `statphys.utils.landau_theory`, for second- and first-order
  transitions. *Done when:* the second-order case gives a Curie-Weiss
  susceptibility above `T_c` and `P^2` linear in `T_c - T` below it,
  and the first-order case jumps at `T_c = T_0 + 3 g_4^2 / (16 g_6 a)`
  `[check]`. *History:* 1949, Devonshire.
- **Surface states** (chapter 17). Tamm and Shockley states of a
  terminated tight-binding chain. *Done when:* a chain with a modified
  end site has one state in the gap that decays exponentially into the
  bulk, at the energy of the closed form. *History:* 1932, Tamm; 1939,
  Shockley.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 26. Smooth and shell parts of the level density

**Why.** The coverage map (`docs/source/coverage/semiclassical.rst`)
shows two chapters of Brack and Bhaduri with no code: the extended
Thomas-Fermi model (chapter 4) and shell effects in finite fermion
systems (chapter 8). The trace formulae that explain shells are
already in `semiclassical`.

**Approach.** One prompt per bullet.
- **Extended Thomas-Fermi** (chapter 4). The Wigner-Kirkwood expansion
  of the level density and particle number to order `hbar^2`. *Done
  when:* for the 3D harmonic oscillator the smooth counting function
  is `(E^3 / 6 + ... ) / (hbar omega)^3` with the `-E / 8`
  correction `[check]`, and it averages the exact staircase. *History:*
  1927 to 1928, Thomas and Fermi; 1933, Wigner and Kirkwood.
- **Strutinsky shell correction** (chapter 8). Strutinsky averaging of
  a spectrum and the shell-correction energy, for spherical cavities
  and harmonic oscillators. *Done when:* the shell energy is a plateau
  in the smoothing width, has minima at the magic numbers, and the
  spherical cavity shows the supershell beat. *History:* 1967,
  Strutinsky; 1991, supershells in sodium clusters (Pedersen and
  others) `[check]`.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 27. Perturbative renormalization and exact lattice methods

**Why.** The coverage map (`docs/source/coverage/statphys.rst`) shows
Kardar's *Statistical Physics of Fields*, chapter 6 (lattice systems)
only partly covered: `statphys.chapters.renormalization` has real-space
decimation only. Chapter 5 (the epsilon expansion,
`statphys.chapters.epsilon_expansion`) is done; see ROADMAP_DONE.md.

**Approach.** One prompt per bullet.
- **Transfer matrices and Migdal-Kadanoff** (chapter 6). The transfer
  matrix of the 1D and strip Ising model, and Migdal-Kadanoff bond
  moving in two dimensions. *Done when:* the 1D free energy matches
  `-T ln(2 cosh(J/T))` at zero field, and the Migdal-Kadanoff
  critical coupling of the square lattice is `K_c = 0.305` against the
  exact 0.4407 `[check]`. *History:* 1941, Kramers and Wannier; 1975
  to 1976, Migdal and Kadanoff.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 28. Stellar evolution, close binaries and active galaxies

**Why.** The coverage map (`docs/source/coverage/astro.rst`) shows
five chapters of Carroll and Ostlie with no code beyond those of items
11 and 18: post-main-sequence evolution (13), the fate of massive stars
(15), close binaries (18), the giant planets (21) and active galaxies
(28).

Stellar lifetimes and the Schönberg-Chandrasekhar limit (chapter 13)
are done; see ROADMAP_DONE.md.

**Approach.** One prompt per bullet, in `astro`.
- **Supernova light curves** (chapter 15). The radioactive tail powered
  by Ni-56 and Co-56 decay, reusing `nuclear.radioactivity`. *Done
  when:* the tail falls at 0.98 mag per 100 days, the Co-56 rate
  `[check]`. *History:* 1969, Colgate and McKee.
- **Roche geometry and accretion** (chapters 18 and 21).
  `roche_potential`, `lagrange_points`, `roche_lobe_radius`
  (Eggleton's fit), `roche_limit` and `accretion_luminosity`. *Done
  when:* L1 to L5 are stationary points of the potential, Eggleton's
  fit is within 1% of the numerical lobe volume, and the fluid Roche
  limit is `2.44 R (rho_M / rho_m)^(1/3)`. *History:* 1849, Roche;
  1983, Eggleton.
- **Active galaxies** (chapter 28). `eddington_luminosity` and
  `superluminal_speed(beta, theta)`. *Done when:* the Eddington
  luminosity is 3.2e4 solar luminosities per solar mass and the
  apparent speed peaks at `gamma beta c` for `cos(theta) = beta`.
  *History:* 1963, Schmidt's quasar redshift; 1966, Rees's superluminal
  motion.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## 29. Gamma decay, nuclear moments and neutrons

**Why.** The coverage map (`docs/source/coverage/nuclear.rst`) shows
Krane's chapter 16 (nuclear spin and moments) with no code, and chapter
12 (neutron physics) and the reactor part of chapter 13 only partly
covered. Chapter 10 (gamma decay, `nuclear/gamma.py`) is done; see
ROADMAP_DONE.md.

**Approach.** One prompt per bullet, in `nuclear`.
- **Nuclear moments** (chapter 16). `schmidt_moment(l, j, nucleon)` and
  the hyperfine splitting. *Done when:* the Schmidt lines match their
  closed forms and bracket the measured moments of the odd-A nuclei in
  Krane's table. *History:* 1937, Schmidt.
- **Neutron moderation and the reactor** (chapters 12 and 13).
  `lethargy_gain(A)`, `collisions_to_thermalize` and
  `four_factor_k_infinity`. *Done when:* hydrogen takes about 18
  collisions and carbon about 114 from 2 MeV to 0.025 eV `[check]`, and
  `k = eta f p epsilon` reproduces a textbook example. *History:* 1934,
  Fermi's slow neutrons; 1942, Chicago Pile-1.

**Done when.** Each bullet's checks pass in its tests and in its
example's `Check` cell, and each history entry has its own example.

## Candidate domains (not scheduled)

A new domain is the maintainer's decision and takes several sessions.
The audit looked for five degree courses. Electromagnetism has a home in
`fields` (former item 14 filled it). Thermodynamics is spread over `statphys`,
engineeringkit's `thermodynamics` and chemistrykit's `thermo`, and waves
and acoustics over `fluids.systems.acoustics`, `classical.systems.chains`,
`optics.wave` and mathematicskit's `pde`; neither needs a domain. Atomic
and nuclear physics do not have a home, and nor does cosmology. Each
draft lists breakthroughs that have no entry today, with dates from
memory.

**`atomic`** (Foot, *Atomic Physics*). An atomic physics course has 13
chapters in Foot, and physicskit covers three of them in three domains:
hydrogen and the Zeeman effect in `quantum`, the two-level atom in
`quantum` and `optics`, condensates in `fields`. Helium beyond the
variational estimate, the alkalis, LS coupling, hyperfine structure,
laser spectroscopy, laser cooling, traps and atom interferometry have no
code. Draft: 1885 to 1888, Balmer and Rydberg; 1916, Einstein's A and B
coefficients; 1921, the Landé g-factor and the anomalous Zeeman effect;
1925, Russell-Saunders coupling and Hund's rules; 1926, Heisenberg's
helium and the exchange splitting; 1929, Hylleraas's helium ground
state; 1930, the Weisskopf-Wigner linewidth and the Voigt profile; 1930,
Fermi's hyperfine contact term; 1947, the Lamb shift; 1950, Ramsey's
separated fields and the caesium clock; 1950, Kastler's optical pumping;
1953, the Paul trap; 1955, the Autler-Townes splitting and (1969) the
Mollow triplet; 1961, the Fano resonance; 1971, saturated-absorption
spectroscopy (Hänsch, Schawlow); 1975 to 1985, Doppler cooling and
optical molasses; 1987, the magneto-optical trap; 1988 to 1989, Sisyphus
cooling; 1991, atom interferometry (Kasevich and Chu); 1995,
Bose-Einstein condensation in a trap; 1995, the Cirac-Zoller gate.

**`nuclear`** (Krane, *Introductory Nuclear Physics*). The domain is
built (see `ROADMAP_DONE.md`). Draft breakthroughs still open: 1932,
Heisenberg's isospin; 1932, Lawrence's cyclotron; 1934, artificial
radioactivity (Joliot-Curie) and Fermi's slow neutrons; 1936, Bohr's
compound nucleus; 1942, Fermi's pile and the four-factor formula; 1953,
the Bohr-Mottelson collective model and rotational bands; 1953 to 1955,
Hofstadter's charge form factors; 1954, the Woods-Saxon potential and the
optical model; 1957, stellar nucleosynthesis (Burbidge, Burbidge, Fowler
and Hoyle); 1958, the Mössbauer effect; 1967, Strutinsky's shell
correction.

**`cosmology`** (Ryden, *Introduction to Cosmology*). Ryden's 12
chapters are served by one class, one example and one history entry in
`relativity`, with the Zel'dovich pancakes, the NFW profile and the
dark-matter entries in `astro`. The first two bullets of item 19 would
be its first modules. Draft: 1917, Einstein's static universe and de
Sitter's; 1929, Hubble's law; 1932, the Einstein-de Sitter model; 1948,
Alpher, Bethe and Gamow, and Alpher and Herman's background temperature;
1965, Penzias and Wilson; 1967, the Sachs-Wolfe effect; 1968, Peebles's
recombination; 1970, baryon acoustic oscillations (Peebles and Yu;
Sunyaev and Zel'dovich); 1972, Gunn and Gott's spherical collapse; 1974,
the Press-Schechter mass function; 1977, the Lee-Weinberg relic density;
1981, Guth's inflation and the horizon and flatness problems; 1982 to
1986, cold dark matter, the growth factor and the transfer function;
1992, COBE's blackbody spectrum and anisotropies; 1998, the accelerating
universe from supernovae; 2003 to 2013, WMAP and Planck's acoustic
peaks; 2005, the acoustic peak in galaxy clustering.
