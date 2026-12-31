"""Movies of the spectral flow. This takes a few minutes."""

import matplotlib.pyplot as plt
import numpy as np
from make_figures import CUTS, FIGURES, RED, plot_bulk, plot_edge
from matplotlib.animation import FuncAnimation, PillowWriter

from softwalls import edge_states, honeycomb, ssh
from softwalls.models import A1, A2, ATOMS, NEIGHBORS

N_FRAMES = 50
TIMES = np.arange(N_FRAMES) / N_FRAMES


def save(figure, update, name):
    movie = FuncAnimation(figure, update, frames=N_FRAMES)
    movie.save(FIGURES / name, writer=PillowWriter(fps=12), dpi=80)
    plt.close(figure)
    print(name, flush=True)


def draw_wall(ax, height):
    """A soft wall on the left of x = 0."""
    ax.imshow(
        np.linspace(1, 0, 100)[None],
        extent=(-3, 0, -height, height),
        cmap="Greys",
        vmax=1.6,
        aspect="equal",
    )


def movie_ssh(name="ssh.gif", nu=5):
    chain = ssh()
    spectra = [edge_states(chain, nu, t) for t in TIMES]
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), width_ratios=(1.4, 1))
    x = np.linspace(-2, 4, 200)
    left.plot(x, nu * np.maximum(-x, 0), "k")
    left.fill_between(x, nu * np.maximum(-x, 0), color="0.8")
    left.set(xlim=(-2, 4), ylim=(-1.5, 6), xlabel="$x$", title="the chain enters the wall")
    left.set_yticks([])
    cells = np.arange(-3, 7)[:, None] + chain.positions
    strong = left.plot([], [], "tab:blue", lw=4)[0]
    weak = left.plot([], [], "tab:blue", lw=1)[0]
    atoms = left.plot([], [], "o", color="tab:blue", ms=8)[0]
    plot_bulk(right, [0, 1], [chain, chain])
    plot_edge(right, TIMES, spectra)
    right.set(xlim=(0, 1), ylim=(-2.5, 4), xlabel="$t$", title="energies")
    line = right.axvline(0, color="k", lw=0.8)
    dots = right.plot([], [], "o", color="tab:red", ms=8)[0]

    def segments(starts, ends):
        x = np.column_stack([starts, ends, np.full(len(starts), np.nan)]).ravel()
        return x, np.full(len(x), -0.7)

    def update(frame):
        t = TIMES[frame]
        x = cells - t
        strong.set_data(*segments(x[:, 0], x[:, 1]))
        weak.set_data(*segments(x[:-1, 1], x[1:, 0]))
        atoms.set_data(x.ravel(), np.full(x.size, -0.7))
        line.set_xdata([t, t])
        dots.set_data(np.full(len(spectra[frame]), t), spectra[frame])

    figure.tight_layout()
    save(figure, update, name)


def movie_graphene(name, mass=0.0, nu=1):
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.6), height_ratios=(3, 2))
    updates = []
    for (top, bottom), (cut, (n, m)) in zip(axes.T, CUTS.items(), strict=True):
        momenta = np.linspace(-0.5, 0.5, 121)
        chains = [honeycomb(n, m, k, mass) for k in momenta]
        scale = max(abs(n * m), 1)
        points = []
        for t in TIMES:
            spectra = [edge_states(chain, nu, scale * t % 1) for chain in chains]
            x = np.repeat(momenta, [len(energies) for energies in spectra])
            points.append((x, np.concatenate(spectra)))
        plot_bulk(top, momenta, chains)
        top.set(title=cut, xlim=(-0.5, 0.5), ylim=(-3.5, 4), xlabel="$k_2$")

        # The crystal, turned so that the wall is vertical.
        v, step = n * A1 + m * A2, n * A1 if n else A1
        normal = np.array([v[1], -v[0]]) / np.linalg.norm(v)
        normal = normal if normal @ step > 0 else -normal
        turn = np.array([normal, [-normal[1], normal[0]]]).T
        cells = np.array([i * A1 + j * A2 for i in range(-14, 15) for j in range(-14, 15)])
        cells = cells[np.linalg.norm(cells, axis=1) < 8]
        atoms = [(cells + atom) @ turn for atom in ATOMS]
        ends = [(cells + ATOMS[1] + r1 * A1 + r2 * A2) @ turn for r1, r2 in NEIGHBORS]
        bonds = np.concatenate([[atoms[0], end, np.full_like(end, np.nan)] for end in ends], axis=1)
        bonds = np.swapaxes(bonds, 0, 1).reshape(-1, 2)
        draw_wall(bottom, 2)
        bottom.set(xlim=(-3, 4), ylim=(-2, 2), xticks=[], yticks=[])
        artists = [
            (top.plot([], [], **RED)[0], None),
            (bottom.plot([], [], "0.3", lw=0.8)[0], bonds),
            (bottom.plot([], [], "o", color="tab:blue", ms=4)[0], atoms[0]),
            (bottom.plot([], [], "o", color="tab:orange", ms=4)[0], atoms[1]),
        ]
        updates.append((artists, points, step @ turn))
    axes[0, 0].set_ylabel("energy")

    def update(frame):
        for artists, points, step in updates:
            for artist, xy in artists:
                data = points[frame] if xy is None else (xy - TIMES[frame] * step).T
                artist.set_data(*data)

    figure.tight_layout()
    save(figure, update, name)


if __name__ == "__main__":
    movie_ssh()
    movie_graphene("graphene.gif")
    movie_graphene("graphene_mass.gif", mass=0.5)
