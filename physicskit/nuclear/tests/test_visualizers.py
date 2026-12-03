"""Smoke tests for physicskit.nuclear.visualizers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import PillowWriter

from physicskit.nuclear.radioactivity import bateman_decay_chain
from physicskit.nuclear.visualizers import animate_decay_chain_bars, plot_decay_chain


def _save(anim, tmp_path, name):
    out = tmp_path / name
    anim.save(out, writer=PillowWriter(fps=10))
    assert out.exists() and out.stat().st_size > 0


def test_plot_decay_chain_returns_figure_and_reuses_ax():
    t = np.linspace(0, 10, 20)
    N = bateman_decay_chain(1000.0, [0.5, 0.2], t)
    fig, ax = plot_decay_chain(t, N)
    assert fig is not None and len(ax.get_lines()) == 2
    _, ax_given = plot_decay_chain(t, N, ax=ax)
    assert ax_given is ax


@pytest.mark.slow
def test_animate_decay_chain_bars_saves_gif(tmp_path):
    t = np.linspace(0, 10, 15)
    N = bateman_decay_chain(1000.0, [0.5, 0.2], t)
    anim = animate_decay_chain_bars(t, N, labels=["Parent", "Daughter"])
    _save(anim, tmp_path, "decay_chain_bars.gif")


def test_animate_decay_chain_bars_given_ax():
    t = np.linspace(0, 10, 10)
    N = bateman_decay_chain(1000.0, [0.5, 0.2], t)
    fig, ax = plt.subplots()
    anim = animate_decay_chain_bars(t, N, ax=ax)
    assert anim._fig is fig
