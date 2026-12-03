Textbook coverage
=================

Each subpackage is checked against the standard textbook of its field,
chapter by chapter. A page lists the chapters in order and marks each one:

- :bdg-success:`covered` -- the chapter's core models are implemented,
  with gallery examples;
- :bdg-warning:`partly covered` -- some of the chapter is implemented,
  and the note says what is not;
- :bdg-danger:`missing` -- nothing yet; the note cites the
  `ROADMAP <https://github.com/cpoli/physicskit/blob/main/ROADMAP.md>`__
  item that will fill it;
- :bdg-info:`sibling kit` -- the topic lives in a sibling toolkit
  (`chemistrykit <https://cpoli.github.io/chemistrykit/>`__,
  `engineeringkit <https://cpoli.github.io/engineeringkit/>`__,
  `mathematicskit <https://cpoli.github.io/mathematicskit/>`__,
  `earthsciencekit <https://cpoli.github.io/earthsciencekit/>`__ or
  `tbkit <https://cpoli.github.io/tbkit/>`__), and the note names the module.

A chapter counts as covered when a student working through it can
reproduce its central results with physicskit. It does not mean every
section and problem is implemented: physicskit is a teaching-depth subset
of each field, not a complete implementation.

.. include:: /_generated/grid_coverage.rst

.. toctree::
   :maxdepth: 1
   :hidden:

   astro
   chaos
   classical
   condensed
   fields
   fluids
   nuclear
   optics
   particle
   plasma
   quantum
   relativity
   rmt
   semiclassical
   statphys
