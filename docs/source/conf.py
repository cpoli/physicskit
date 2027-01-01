"""Sphinx configuration for physicskit."""

import os
import sys
from importlib.metadata import version as _pkg_version
from pathlib import Path

sys.path.insert(0, os.path.abspath("../.."))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import gallery_cache  # noqa: E402  (docs/gallery_cache.py)

# Before anything imports numba: its own cache misses edits to a callee in another file.
gallery_cache.use_numba_cache()

project = "physicskit"
copyright = "2026, physicskit contributors"
author = "physicskit team"
version = _pkg_version("physicskit")
release = version

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Supports NumPy-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = False
# Consistent with napoleon_use_param above: render a docstring's
# "Attributes" section as a :ivar: field list rather than individual
# ".. attribute::" directives. Without this, a dataclass whose docstring
# documents its fields (for the description text) collides with
# autodoc's own automatic per-field attribute documentation, producing
# "duplicate object description" warnings for every such field.
napoleon_use_ivar = True

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Single source of truth for the 15 physics subpackages. Every card grid
# (homepage, api/index, examples/index, history/index, and the per-subpackage
# hub pages) and the cross-link strip atop each api/examples/history page is
# generated from this table by _generate_subpackage_docs() below, instead of
# being hand-duplicated across five-plus RST files that used to drift out of
# sync with each other (different card ordering, stale blurbs, etc.).
SUBPACKAGES = [
    {
        "name": "astro",
        "category": "Mechanics & Dynamics",
        "blurb": "Stellar structure, N-body dynamics, orbital mechanics, galactic dynamics.",
    },
    {
        "name": "chaos",
        "category": "Mechanics & Dynamics",
        "blurb": "Chaotic dynamical systems and 2D quantum billiards.",
    },
    {
        "name": "classical",
        "category": "Mechanics & Dynamics",
        "blurb": "Classical (Newtonian/Lagrangian/Hamiltonian) mechanics.",
    },
    {
        "name": "condensed",
        "category": "Quantum & Statistical",
        "blurb": "Tight-binding models, topological band theory, semiconductors, magnetism, superconductivity.",
    },
    {
        "name": "fields",
        "category": "Waves & Fields",
        "blurb": "Electrostatics, induction, radiation, fields in matter, FDTD, solitons, BEC vortex lattices.",
    },
    {
        "name": "fluids",
        "category": "Fluids",
        # Predates the "<name>_breakthroughs" naming convention used by every
        # other subpackage's history page.
        "history_doc": "fluid_breakthroughs",
        "blurb": "Potential flow, viscous flow, vortex dynamics, instabilities, compressible flow, Navier-Stokes.",
    },
    {
        "name": "nuclear",
        "category": "Quantum & Statistical",
        "blurb": "Radioactivity, alpha and gamma decay, the liquid-drop and shell models, the deuteron, reactions, fission, stopping power.",
    },
    {
        "name": "optics",
        "category": "Waves & Fields",
        "blurb": "Ray/wave/Gaussian-beam optics and quantum optics.",
    },
    {
        "name": "particle",
        "category": "Mechanics & Dynamics",
        "blurb": "Relativistic kinematics, decays, the quark model, the weak interaction, QCD, collider physics.",
    },
    {
        "name": "plasma",
        "category": "Waves & Fields",
        "blurb": "Single-particle motion, magnetohydrodynamics, cold-plasma waves, kinetic theory.",
    },
    {
        "name": "quantum",
        "category": "Quantum & Statistical",
        "blurb": "Quantum mechanics: wave packets, potentials, entanglement.",
    },
    {
        "name": "relativity",
        "category": "Mechanics & Dynamics",
        "blurb": "Special and numerical general relativity: black holes, lensing, gravitational waves.",
    },
    {
        "name": "rmt",
        "category": "Quantum & Statistical",
        "blurb": "Random matrix theory, organized around Dyson's threefold way.",
    },
    {
        "name": "semiclassical",
        "category": "Quantum & Statistical",
        "blurb": "WKB/EBK quantization, semiclassical propagators, the Gutzwiller trace formula, and quantum scarring.",
    },
    {
        "name": "statphys",
        "category": "Quantum & Statistical",
        "blurb": "Statistical mechanics: lattice models, molecular dynamics, criticality.",
    },
]

for _s in SUBPACKAGES:
    _s.setdefault("history_doc", f"{_s['name']}_breakthroughs")
    # Every subpackage's "Examples" link goes straight to its sphinx-gallery
    # index (:orphan: like every such index -- meant to be linked to
    # directly rather than placed in a toctree). Where a narrative tutorial
    # also exists, that gallery's examples/<name>/README.rst header links
    # out to it, so there's no separate examples/<name>.rst stub page whose
    # only job is forwarding to one or the other.
    _s["examples_doc"] = f"api/gallery/{_s['name']}/index"
del _s

_CATEGORY_ORDER = ["Mechanics & Dynamics", "Waves & Fields", "Quantum & Statistical", "Fluids"]

# Subpackages with a sphinx-gallery-formatted examples/<name>/ directory.
_GALLERY_SUBPACKAGES = [s["name"] for s in SUBPACKAGES]

sphinx_gallery_conf = {
    "examples_dirs": [f"../../examples/{name}" for name in _GALLERY_SUBPACKAGES],
    "gallery_dirs": [f"api/gallery/{name}" for name in _GALLERY_SUBPACKAGES],
    "filename_pattern": r"/plot_",
    "download_all_examples": False,
    "within_subsection_order": "FileNameSortKey",
    "remove_config_comments": True,
    # (True, "html5") uses matplotlib's ffmpeg writer to embed a real
    # compressed <video> element; the default (True alone, i.e. jshtml)
    # instead embeds every frame as its own full-resolution base64 PNG,
    # which is why two gallery pages previously reached ~50MB each.
    "matplotlib_animations": (True, "html5"),
    # gallery_cache.trace records what each example runs, so that only a change to it
    # reruns the example. Named by strings, because Sphinx rebuilds every page when a
    # value here cannot be pickled.
    "reset_modules": (
        "matplotlib",
        "seaborn",
        "gallery_reset.raise_animation_embed_limit",
        "gallery_cache.trace",
    ),
    "reset_modules_order": "both",
    # Lets ".. minigallery::" (used throughout docs/source/history/) resolve
    # fully-qualified object names in addition to the file paths/globs it
    # already handles, and is required for it to not warn about falling
    # back to file-path resolution on every single invocation.
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("physicskit",),
    # A failed Check-cell assert must fail the build (these are the
    # defaults, stated so nobody flips them to get a green build).
    "abort_on_example_error": False,
    "only_warn_on_example_error": False,
    # Run the examples in one worker process per core; PHYSICSKIT_GALLERY_JOBS=1
    # runs them one at a time in the Sphinx process instead.
    "parallel": int(os.environ.get("PHYSICSKIT_GALLERY_JOBS", os.cpu_count() or 1)),
}

# Set this to the regex from docs/select_examples.py to execute only the
# examples a change set edits, or that import a module it edits. They are
# re-run even when their own source is unchanged, which sphinx-gallery's
# md5 check would otherwise skip. The rest come from the existing gallery
# output, or are rendered without output.
_gallery_pattern = os.environ.get("PHYSICSKIT_GALLERY_PATTERN")
if _gallery_pattern:
    sphinx_gallery_conf["filename_pattern"] = _gallery_pattern
    sphinx_gallery_conf["run_stale_examples"] = True

# Merging seven previously-independent packages into one Sphinx namespace
# means common attribute names (e.g. "dim", "ndof") are now genuinely
# ambiguous across unrelated classes; autolinking to a single target for
# them isn't meaningful, so treat those as non-fatal rather than broken links.
suppress_warnings = ["ref.python"]

html_theme = "pydata_sphinx_theme"

# Search-engine metadata: sphinx-sitemap writes sitemap.xml with absolute
# URLs from html_baseurl, and sphinxext-opengraph adds a <meta
# name="description"> plus og:* link-preview tags from each page's text.
# html_baseurl also gives every page a <link rel="canonical">.
html_baseurl = "https://cpoli.github.io/physicskit/"
html_title = project
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    # Listed as the bare site root instead; see _homepage_at_site_root.
    "index.html",
    "search.html",
    "genindex.html",
    "py-modindex.html",
    "*sg_execution_times.html",
    "_modules/*",
    # Include-only fragments (card grids, nav strips), not standalone pages.
    "_generated/grid_*",
    "_generated/vars.html",
    "_generated/nav/*",
]
ogp_site_url = html_baseurl
ogp_site_name = project
ogp_image = html_baseurl + "_static/images/physicskit_logo.png"
ogp_social_cards = {"enable": False}

# Page-view counts with GoatCounter (no cookies, no personal data). One
# site, cpoli.goatcounter.com, covers every cpoli.github.io project; the
# URL path tells the kits apart.
html_js_files = [
    (
        "https://gc.zgo.at/count.js",
        {"async": "async", "data-goatcounter": "https://cpoli.goatcounter.com/count"},
    ),
]
html_logo = "_static/images/physicskit_logo_transparent.png"
html_theme_options = {
    "github_url": "https://github.com/cpoli/physicskit",
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/physicskit/",
            "icon": "fa-brands fa-python",
            "type": "fontawesome",
        },
        {
            "name": "Charles Poli",
            "url": "https://cpoli.github.io/",
            "icon": "fa-solid fa-user",
            "type": "fontawesome",
        },
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "navigation_depth": 2,
    "logo": {
        "alt_text": "physicskit logo",
    },
}
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

# The installed pydata_sphinx_theme (0.21.0) no longer declares
# 'default_mode' as a valid html_theme_options key (theme.conf's
# [options] section dropped it), so passing it there is silently
# ignored -- Sphinx warns "unsupported theme option" and the site falls
# back to following the visitor's OS light/dark preference instead of a
# fixed default. The theme's layout.html template still reads
# `default_mode` from the general Jinja context though, which
# html_context feeds directly, so setting it here is what actually
# takes effect.
html_context = {
    "default_mode": "dark",
}


def _card(link, blurb, link_title):
    """One sphinx-design grid-item-card, indented for direct concatenation into a ``.. grid::`` block."""
    return f"   .. grid-item-card:: {link_title}\n      :link: {link}\n      :link-type: doc\n\n      {blurb}\n\n"


def _grid(cards):
    return ".. grid:: 1 2 3 3\n   :gutter: 2\n\n" + "".join(cards)


def _grouped_grid(link_fn):
    """A ``.. grid::`` per category (in _CATEGORY_ORDER), each preceded by a
    rubric heading, with ``link_fn(subpackage)`` giving each card's target.
    Shared by the homepage hub grid and the api/examples/history grids so
    they show the same Mechanics & Dynamics / Waves & Fields / Quantum &
    Statistical / Fluids grouping instead of a flat alphabetical list.
    """
    parts = []
    for category in _CATEGORY_ORDER:
        members = [s for s in SUBPACKAGES if s["category"] == category]
        if not members:
            continue
        parts.append(f".. rubric:: {category}\n\n")
        parts.append(_grid([_card(link_fn(s), s["blurb"], f"physicskit.{s['name']}") for s in members]))
        parts.append("\n")
    return "".join(parts)


def _write(path: Path, text: str):
    # An unchanged file keeps its modification time, or Sphinx rebuilds every page using it.
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _generate_subpackage_docs(app):
    """Generate the card grids, per-subpackage hub pages, and cross-link
    strips derived from SUBPACKAGES.

    Runs at "builder-inited", the same point sphinx-gallery uses to write
    its own generated RST, so the output exists before Sphinx reads any
    source file that ``.. include::``/``.. toctree::``\\ s it. Everything
    lands under _generated/ (gitignored, like api/gallery/) rather than
    being committed, since it's entirely derived from SUBPACKAGES above --
    there's nothing hand-authored in it to keep in version control.
    """
    out = Path(app.srcdir) / "_generated"

    # RST substitutions for numbers/facts derived from SUBPACKAGES, so prose
    # elsewhere (e.g. the homepage's "N domains" pitch) doesn't hardcode a
    # count that silently goes stale the next time a subpackage is added.
    _write(out / "vars.rst", f".. |num_subpackages| replace:: {len(SUBPACKAGES)}\n")

    # Category-grouped grids (Mechanics & Dynamics / Waves & Fields / Quantum
    # & Statistical / Fluids) reused by index.rst, api/index.rst,
    # examples/index.rst, and history/index.rst, so those five-plus listings
    # of the same 15 subpackages -- and their grouping -- come from one
    # place instead of being hand-copied (and drifting) independently.
    _write(out / "grid_api.rst", _grouped_grid(lambda s: f"/api/{s['name']}"))
    _write(out / "grid_examples.rst", _grouped_grid(lambda s: f"/{s['examples_doc']}"))
    _write(out / "grid_history.rst", _grouped_grid(lambda s: f"/history/{s['history_doc']}"))
    _write(out / "grid_coverage.rst", _grouped_grid(lambda s: f"/coverage/{s['name']}"))

    # Domain-first homepage grid: same grouping, linking to each
    # subpackage's own hub page rather than straight into a single
    # History/Examples/API silo.
    _write(out / "grid_hub.rst", _grouped_grid(lambda s: f"/_generated/subpackages/{s['name']}"))

    # Per-subpackage hub page: History, Examples, and API reference as
    # three equally-weighted doors into the same domain, so a reader who
    # wants "everything about optics" doesn't have to browse three
    # separate site-wide sections to find optics in each of them.
    hub_dir = out / "subpackages"
    for s in SUBPACKAGES:
        name = s["name"]
        title = f"physicskit.{name}"
        cards = _grid(
            [
                _card(
                    f"/history/{s['history_doc']}",
                    "The foundational breakthroughs behind this subpackage, linked to the implementation.",
                    "History",
                ),
                _card(
                    f"/{s['examples_doc']}",
                    "Runnable tutorials and the full example gallery.",
                    "Examples",
                ),
                _card(
                    f"/api/{name}",
                    "Every public class and function.",
                    "API reference",
                ),
                _card(
                    f"/coverage/{name}",
                    "The domain's standard textbook, chapter by chapter, mapped to modules and examples.",
                    "Textbook coverage",
                ),
            ]
        )
        _write(hub_dir / f"{name}.rst", f"{title}\n{'=' * len(title)}\n\n{s['blurb']}\n\n{cards}")

    # Cross-link strip included atop each hand-authored api/<name>.rst,
    # examples/<name>.rst, and history/<name>_breakthroughs.rst page, so a
    # reader who lands on just one of the three (e.g. from a search
    # engine) can discover the other two for the same subpackage.
    nav_dir = out / "nav"
    for s in SUBPACKAGES:
        name = s["name"]
        links = [
            f":doc:`physicskit.{name} hub </_generated/subpackages/{name}>`",
            f":doc:`History </history/{s['history_doc']}>`",
            f":doc:`Examples </{s['examples_doc']}>`",
            f":doc:`API reference </api/{name}>`",
            f":doc:`Textbook coverage </coverage/{name}>`",
        ]
        _write(nav_dir / f"{name}.rst", f".. container:: subpkg-nav\n\n   {' · '.join(links)}\n")


def _homepage_at_site_root(app, pagename, templatename, context, doctree):
    """Give the homepage the site root, not /index.html, as its one address.

    External links point at the root. With index.html as the canonical URL,
    search engines treat the root as an alternate page and don't index it.
    """
    if pagename != app.config.root_doc or app.builder.name != "html":
        return
    root = app.config.html_baseurl
    context["pageurl"] = root
    context["metatags"] = context.get("metatags", "").replace(f'content="{root}index.html"', f'content="{root}"')
    app.sitemap_links.put(("", None))


def setup(app):
    app.connect("builder-inited", _generate_subpackage_docs)
    # Before sphinx-gallery (priority 500) decides which examples to skip.
    app.connect("builder-inited", gallery_cache.refresh, priority=100)
    app.connect("build-finished", gallery_cache.save_mtimes)
    # After the theme and sphinxext-opengraph have set their own URLs.
    app.connect("html-page-context", _homepage_at_site_root, priority=900)
