"""Compute and plot all the figures. This takes a few minutes."""

from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from softwalls import bulk_bands, edge_states, honeycomb, ssh

FIGURES = Path(__file__).parents[1] / "figures"
CUTS = {"zigzag": (0, 1), "armchair": (-1, 1), "angle": (-1, 2)}
GREY = {"color": "0.6", "linewidth": 0}
RED = {"color": "tab:red", "linestyle": "", "marker": ".", "markersize": 2.5}


def plot_bulk(ax, x, chains):
    bands = np.array([bulk_bands(chain) for chain in chains])
    for j in range(bands.shape[1]):
        ax.fill_between(x, bands[:, j, 0], bands[:, j, 1], **GREY)


def plot_edge(ax, x, spectra):
    for value, energies in zip(x, spectra, strict=True):
        ax.plot(np.full(len(energies), value), energies, **RED)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=150)
    plt.close(figure)
    print(name, flush=True)


def figure_ssh():
    """Figure 4 of the article."""
    chain, times = ssh(), np.linspace(0, 1, 201)
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    for ax, nu in zip(axes, (0.5, 1, 5, 10), strict=True):
        plot_bulk(ax, [0, 1], [chain, chain])
        plot_edge(ax, times, [edge_states(chain, nu, t) for t in times])
        ax.set(title=rf"$\nu = {nu}$", xlabel="$t$", xlim=(0, 1), ylim=(-2.5, 4))
    axes[0].set_ylabel("energy")
    save(figure, "fig4_ssh.png")


def figure_graphene_momentum():
    """Figure 7 of the article."""
    times = (0, 0.2, 0.4, 0.6, 0.8)
    figure, axes = plt.subplots(
        len(times), 3, figsize=(12, 15), sharey=True, sharex="col", width_ratios=(2, 2, 1)
    )
    for column, (name, (n, m)) in zip(axes.T, CUTS.items(), strict=True):
        momenta = np.linspace(-0.5, 0.5, 151 if name != "angle" else 91)
        chains = [honeycomb(n, m, k) for k in momenta]
        # In the article, t is relative to the vector n a1, which contains |n m| periods.
        scale = max(abs(n * m), 1)
        x = momenta * 4 * np.pi / sqrt(3) / max(abs(m), 1)
        for ax, t in zip(column, times, strict=True):
            plot_bulk(ax, x, chains)
            plot_edge(ax, x, [edge_states(chain, 1, scale * t % 1) for chain in chains])
            ax.set(title=f"{name}, $t = {t}$", ylim=(-3.5, 4))
        column[-1].set_xlabel("$k_2$")
    save(figure, "fig7_graphene_momentum.png")


def figure_graphene_time():
    """Figure 8 of the article."""
    times = np.linspace(0, 1, 151)
    figure, axes = plt.subplots(3, 3, figsize=(12, 11), sharex=True, sharey=True)
    for row, nu in zip(axes, (0.5, 1, 5), strict=True):
        for ax, (name, (n, m)) in zip(row, CUTS.items(), strict=True):
            chain, scale = honeycomb(n, m, 1 / 6), max(abs(n * m), 1)
            plot_bulk(ax, [0, 1], [chain, chain])
            plot_edge(ax, times, [edge_states(chain, nu, scale * t % 1) for t in times])
            ax.set(title=rf"{name}, $\nu = {nu}$", xlim=(0, 1), ylim=(-3.5, 4))
    for ax in axes[-1]:
        ax.set_xlabel("$t$")
    save(figure, "fig8_graphene_time.png")


def figure_angles():
    """Not in the article: walls which are closer and closer to an irrational angle.

    First row: graphene. The gap at fixed k closes, because the projections of the Dirac cones get
    closer. Second row: the two atoms have the energies +-0.5, which opens a gap for all k.
    """
    nu, momenta = 1, np.linspace(-0.5, 0.5, 121)
    angles = ((0, 1), (-1, 1), (-1, 2), (-2, 3), (-3, 5), (-5, 8))
    figure, axes = plt.subplots(2, len(angles), figsize=(14, 7), sharex=True, sharey=True)
    for row, mass in zip(axes, (0, 0.5), strict=True):
        for ax, (n, m) in zip(row, angles, strict=True):
            chains = [honeycomb(n, m, k, mass) for k in momenta]
            spectra = [edge_states(chain, nu, 0, top=1.2) for chain in chains]
            plot_bulk(ax, momenta, chains)
            plot_edge(ax, momenta, spectra)
            ax.set(title=f"$({n}, {m})$", xlim=(-0.5, 0.5), ylim=(-1.2, 1.2))
            counts = [np.sum(np.abs(energies) < mass) for energies in spectra]
            bound = int(2 * mass / (nu * chains[0].period) + 1e-9)
            count = f"{min(counts)} to {max(counts)}, lower bound {bound}"
            print(f"mass {mass}, ({n}, {m}), edge states with |E| < mass: {count}")
    for ax in axes[1]:
        ax.set_xlabel("$k_2$")
    axes[0, 0].set_ylabel("energy (graphene)")
    axes[1, 0].set_ylabel("energy (graphene with a mass)")
    save(figure, "irrational_angle.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    figure_ssh()
    figure_angles()
    figure_graphene_time()
    figure_graphene_momentum()
