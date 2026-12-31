# Edge states and soft walls

[![tests](https://github.com/davidgontier/soft-wall-edge-states/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/soft-wall-edge-states/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2403.02462-b31b1b.svg)](https://arxiv.org/abs/2403.02462)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Push a wall slowly through a crystal. Some states get stuck along the wall, and their energies move from one band to the next one.

![Graphene](figures/graphene.gif)

*Graphene pushed into a soft wall (in grey, on the left), for three orientations. Top: the energies, as a function of the momentum $k_2$ along the wall. Grey: bulk spectrum, with the Dirac cones. Red: edge states.*

This code computes these edge states, for the SSH chain and for graphene. It goes with the article

> C. Gómez Araya, D. Gontier and H. Van Den Bosch, *Edge states for tight-binding operators with soft walls*, Commun. Math. Phys. 406, 160 (2025).
> [Journal](https://doi.org/10.1007/s00220-025-05326-1), [arXiv](https://arxiv.org/abs/2403.02462)

I wrote the initial code in 2023 and 2024. It was entirely rewritten by Claude Opus 5.6 in 2026.

## The result

Take a periodic tight-binding model, and add a potential which goes to $+\infty$ on the left, and to $0$ on the right: this is a **soft wall**. Let $E$ be an energy in a gap, with $N$ bands below it. When the wall moves by one cell, exactly $N$ energies cross $E$ upwards (net number), whatever the shape of the wall.

![SSH chain](figures/ssh.gif)

*SSH chain. One energy crosses the gap between the two bands, and two energies cross any level above them.*

If the wall is not too steep compared to the gap, there are edge states at any time. In dimension two, if the gap stays open, there are more and more of them when the wall is parallel to a longer vector $n a_1 + m a_2$ of the lattice. Here, the wall gets closer and closer to an irrational angle:

![Irrational angle](figures/irrational_angle.png)

*First row: graphene. The gaps close at the Dirac cones. Second row: Similar, but for graphene with mass (the two atoms of each cell have different energies).*

## Use it

You need Python 3.10 or later.

```bash
git clone https://github.com/davidgontier/soft-wall-edge-states.git
cd soft-wall-edge-states
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/make_figures.py  # 3 minutes
python scripts/make_movies.py  # 8 minutes
```

```python
from softwalls import edge_states, honeycomb, spectral_flow, ssh

edge_states(ssh(j1=1.5, j2=0.5), nu=1, t=0.2)
spectral_flow(ssh(), nu=1, energy=0)  # -1

# Graphene, with a wall parallel to -a1 + 2 a2, for the momentum k = 0.2 along the wall.
edge_states(honeycomb(-1, 2, k=0.2), nu=1, t=0)
```

The wall is $w(x) = \nu \max(-x, 0)$. By convention, the spectral flow is negative when the energies go up.

## How does it work?

- **Graphene.** The vector $v = n a_1 + m a_2$ belongs to a basis of the lattice, if $n$ and $m$ are coprime. For a fixed momentum along $v$, we get a chain with two atoms per cell (hence a SSH-like model), for any rational angle.
- **Edge states.** We cut the chain far from the wall, and we compute the eigenvalues in the gaps. The cut creates spurious states: we remove the ones which are not localized near the wall.


## More figures

For graphene with mass:

![Graphene with a mass](figures/graphene_mass.gif)

