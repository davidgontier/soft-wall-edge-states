"""One-dimensional periodic tight-binding models."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np


@dataclass(frozen=True)
class Chain:
    """The operator ``(H psi)_n = sum_m h(m) psi_{n-m}`` on ``l^2(Z, C^N)``.

    ``kernel[m]`` is the matrix ``h(m)`` for ``m >= 0``, and ``h(-m)`` is its adjoint. The atom
    ``i`` of the cell ``n`` is at the position ``period * n + positions[i]``.
    """

    kernel: np.ndarray
    positions: np.ndarray
    period: float = 1.0

    @classmethod
    def from_bonds(cls, bonds, positions, period=1.0, onsite=0.0) -> Chain:
        """Each bond is ``(m, i, j, value)``: ``value`` is the entry ``(i, j)`` of ``h(m)``."""
        n = len(positions)
        kernel = np.zeros((1 + max(abs(m) for m, *_ in bonds), n, n), dtype=complex)
        kernel[0] = np.diag(np.broadcast_to(onsite, n))
        for m, i, j, value in bonds:
            if m >= 0:
                kernel[m, i, j] += value
            if m <= 0:
                kernel[-m, j, i] += np.conj(value)
        return cls(kernel, np.asarray(positions, dtype=float), period)

    def bloch(self, k) -> np.ndarray:
        """The matrices ``H_k = sum_m h(m) exp(-i k m)``."""
        phases = np.exp(-1j * np.multiply.outer(k, np.arange(1, len(self.kernel))))
        half = np.tensordot(phases, self.kernel[1:], axes=1)
        return self.kernel[0] + half + np.conj(np.swapaxes(half, -1, -2))


def ssh(j1: float = 1.5, j2: float = 0.5, d1: float = 0.25) -> Chain:
    """The SSH chain. The two atoms of a cell are at distance ``d1``, with hopping ``j1``."""
    return Chain.from_bonds([(0, 0, 1, j1), (-1, 1, 0, j2)], [0.0, d1])


A1 = np.array([1.0, -np.sqrt(3)]) / 2
A2 = np.array([1.0, np.sqrt(3)]) / 2
ATOMS = np.array([(A1 + 2 * A2) / 3, (2 * A1 + A2) / 3])
# The neighbors of the atom 1 of the cell R are the atoms 2 of the cells R, R - a1 and R + a2.
NEIGHBORS = ((0, 0), (-1, 0), (0, 1))


def honeycomb(n: int, m: int, k: float, mass: float = 0.0) -> Chain:
    """The Wallace model of graphene, for a wall parallel to ``v = n a1 + m a2``.

    The operator commutes with the translation by ``v``: we take the fiber with the phase
    ``exp(2 i pi k)``. The numbers ``n`` and ``m`` must be coprime. Then there is a vector ``u``
    such that ``(v, u)`` is another basis of the lattice, and the fiber is a chain with only two
    atoms per cell. We can add the energy ``mass`` on the atoms 1, and ``-mass`` on the atoms 2.
    """
    if gcd(n, m) != 1:
        raise ValueError("n and m must be coprime")
    # u = p a1 + q a2, with n q - m p = 1.
    q = next(q for q in range(abs(m) + 1) if (n * q - 1) % m == 0) if m else n
    p = (n * q - 1) // m if m else 0
    v, u = n * A1 + m * A2, p * A1 + q * A2
    normal = np.array([v[1], -v[0]]) / np.linalg.norm(v)
    forward = n * A1 if n else A1  # the wall moves in this direction
    if normal @ forward < 0:
        normal = -normal
    if normal @ u < 0:
        p, q, u = -p, -q, -u
    det = n * q - m * p
    bonds = []
    for r1, r2 in NEIGHBORS:  # r1 a1 + r2 a2 = alpha v + beta u
        alpha, beta = (r1 * q - r2 * p) * det, (n * r2 - m * r1) * det
        bonds.append((-beta, 0, 1, np.exp(2j * np.pi * k * alpha)))
    return Chain.from_bonds(bonds, ATOMS @ normal, float(u @ normal), onsite=(mass, -mass))
