"""Bulk and edge spectra.

The soft wall is the potential ``w(x) = nu * max(-x, 0)``. At time ``t``, it is translated by ``t``
periods of the chain.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigvals_banded
from scipy.optimize import minimize_scalar
from scipy.sparse import dia_array
from scipy.sparse.linalg import eigsh

from .models import Chain


def bulk_bands(chain: Chain, n_grid: int = 60) -> np.ndarray:
    """The Bloch bands, as an array of intervals (min, max), in increasing order."""
    n_grid *= len(chain.kernel)
    grid = 2 * np.pi * np.arange(n_grid) / n_grid
    values = np.linalg.eigvalsh(chain.bloch(grid))
    bands = []
    for j in range(values.shape[1]):
        ends = []
        for sign in (1, -1):
            k = grid[np.argmin(sign * values[:, j])]
            best = minimize_scalar(
                lambda x, j=j, sign=sign: sign * np.linalg.eigvalsh(chain.bloch(x))[j],
                bounds=(k - grid[1], k + grid[1]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            ends.append(sign * min(best.fun, np.min(sign * values[:, j])))
        bands.append(ends)
    return np.array(bands)


def gaps(chain: Chain, top: float) -> list[tuple[float, float, int]]:
    """The gaps below the energy ``top``, as (min, max, number of bands below the gap)."""
    bands = bulk_bands(chain)
    found = []
    for j, band in enumerate(bands):
        upper = bands[j + 1, 0] if j + 1 < len(bands) else top
        if upper > band[1]:
            found.append((band[1], upper, j + 1))
    return found


def _edge_matrix(chain: Chain, nu: float, t: float, top: float, length: float):
    """The edge Hamiltonian in a finite box, in lower banded form, and the positions.

    On the left, we stop when the wall is much higher than ``top``. On the right, the box has the
    given length (in the unit of the positions).
    """
    n_left = int(np.ceil((top + 10) / (nu * chain.period))) + 5
    n_left = max(n_left, 5 * len(chain.kernel))
    n_right = int(np.ceil(length / chain.period))
    n_cells, n = n_left + n_right, len(chain.positions)
    cells = np.arange(-n_left, n_right)
    positions = (chain.period * cells[:, None] + chain.positions).ravel()
    banded = np.zeros((n * len(chain.kernel), n * n_cells), dtype=complex)
    for m, h in enumerate(chain.kernel):
        for i in range(n):
            for j in range(n):
                if (offset := m * n + i - j) >= 0:
                    banded[offset, j::n][: n_cells - m] = h[i, j]
    banded[0] += nu * np.maximum(chain.period * t - positions, 0)
    return banded, positions


def edge_states(
    chain: Chain, nu: float, t: float, *, top: float = 4.0, length: float = 60.0
) -> np.ndarray:
    """The eigenvalues of the edge Hamiltonian in the gaps of the bulk, below ``top``.

    The end of the box creates spurious states: we remove the ones localized in its right half.
    """
    banded, positions = _edge_matrix(chain, nu, t, top, length)
    far = positions > length / 2
    n = len(positions)
    lower = dia_array((banded, -np.arange(len(banded))), shape=(n, n))
    matrix = lower + dia_array((banded[1:], -np.arange(1, len(banded))), shape=(n, n)).conj().T
    matrix = matrix.tocsc()
    found = []
    for low, high, _ in gaps(chain, top):
        # First, we count the eigenvalues in the gap. Then, we compute the closest ones to its
        # center, with their eigenvectors.
        count = len(eigvals_banded(banded, lower=True, select="v", select_range=(low, high)))
        if count:
            center = (low + high) / 2 + 1e-7 * (high - low)  # not exactly an eigenvalue
            values, vectors = eigsh(matrix, k=count, sigma=center, v0=np.ones(n))
            found.append(np.sort(values[np.sum(np.abs(vectors[far]) ** 2, axis=0) < 0.5]))
    return np.concatenate(found) if found else np.empty(0)


def spectral_flow(chain: Chain, nu: float, energy: float, *, length: float = 60.0) -> int:
    """The number of eigenvalues which cross ``energy`` downwards, when ``t`` goes from 0 to 1.

    In the finite box, this is the variation of the number of eigenvalues below ``energy``. The
    spurious states at the end of the box do not feel the wall, so they do not contribute.
    """
    counts = []
    for t in (0.0, 1.0):
        banded, _ = _edge_matrix(chain, nu, t, energy, length)
        counts.append(int(np.sum(eigvals_banded(banded, lower=True) < energy)))
    return counts[1] - counts[0]
