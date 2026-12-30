Lagrangian mechanics
--------------------

Systems whose equations of motion are derived symbolically from a
Lagrangian :math:`L(q, \dot q, t)` via
:class:`~physicskit.classical.utils.symbolic.LagrangianEngine` -- a double
pendulum, a bead on a rotating hoop, coupled oscillators, and an elastic
(spring) pendulum showing 1:2 autoparametric resonance -- including one
built entirely from scratch, outside :mod:`physicskit.classical.systems`,
showing the raw symbolic-derivation workflow directly -- and the
principle of least action behind it all, found by minimizing a
discretized action directly -- and the problem that started the
calculus of variations, Bernoulli's brachistochrone, solved the same way
(:mod:`physicskit.classical.systems.variational`).
