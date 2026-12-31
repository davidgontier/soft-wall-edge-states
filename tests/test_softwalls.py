import numpy as np
import pytest

from softwalls import Chain, bulk_bands, edge_states, gaps, honeycomb, spectral_flow, ssh
from softwalls.models import A1, A2, ATOMS, NEIGHBORS

ANGLES = [(0, 1), (1, 0), (-1, 1), (-1, 2), (2, -1), (-2, 3), (3, 5)]


def random_chain(seed, n=3, reach=2):
    rng = np.random.default_rng(seed)
    kernel = rng.normal(size=(reach + 1, n, n)) + 1j * rng.normal(size=(reach + 1, n, n))
    kernel *= 0.15
    kernel[0] = kernel[0] + kernel[0].conj().T + np.diag([-2.0, 0.0, 2.0])
    return Chain(kernel, rng.uniform(size=n))


def test_neighbors_are_the_closest_atoms():
    for r1, r2 in NEIGHBORS:
        distance = np.linalg.norm(ATOMS[1] + r1 * A1 + r2 * A2 - ATOMS[0])
        assert distance == pytest.approx(1 / np.sqrt(3))


def test_bands_of_the_ssh_chain():
    assert bulk_bands(ssh(1.5, 0.5)) == pytest.approx(np.array([[-2, -1], [1, 2]]))


@pytest.mark.parametrize("n, m", ANGLES)
def test_all_the_angles_describe_the_same_lattice(n, m):
    # The energies of the Wallace model are +-|1 + exp(-i a) + exp(i b)|, with a = k.a1, b = k.a2.
    k1 = np.linspace(0, 2 * np.pi, 5001)
    for a, b in np.random.default_rng(0).uniform(0, 2 * np.pi, size=(5, 2)):
        chain = honeycomb(n, m, (n * a + m * b) / (2 * np.pi))
        energies = np.linalg.eigvalsh(chain.bloch(k1))[:, 1]
        assert np.min(np.abs(energies - abs(1 + np.exp(-1j * a) + np.exp(1j * b)))) < 1e-2
    length = np.linalg.norm(n * A1 + m * A2)
    assert chain.period == pytest.approx(np.sqrt(3) / 2 / length)


@pytest.mark.parametrize("nu", [0.5, 5])
def test_spectral_flow_of_the_ssh_chain(nu):
    assert spectral_flow(ssh(), nu, 0.1) == -1
    assert spectral_flow(ssh(), nu, 2.5) == -2


@pytest.mark.parametrize("seed", range(6))
def test_spectral_flow_of_random_chains(seed):
    chain = random_chain(seed)
    for low, high, n_bands in gaps(chain, top=6):
        if high - low > 0.1:
            assert spectral_flow(chain, 1.3, (low + high) / 2) == -n_bands


@pytest.mark.parametrize("n, m", ANGLES)
def test_spectral_flow_of_the_honeycomb_lattice(n, m):
    chain = honeycomb(n, m, 0.2, mass=0.5)
    assert spectral_flow(chain, 1, 0.1) == -1
    assert spectral_flow(chain, 1, 3.5) == -2


@pytest.mark.parametrize("n, m", ANGLES)
def test_lower_bound_on_the_number_of_edge_states(n, m):
    chain, nu = honeycomb(n, m, 0.1, mass=0.5), 0.8
    values = edge_states(chain, nu, 0.3, top=3)
    low, high, _ = gaps(chain, top=3)[0]
    values = values[(values > low) & (values < high)]
    assert len(values) >= int((high - low) / (nu * chain.period))
    assert np.all(np.diff(np.concatenate([[low], values, [high]])) <= nu * chain.period + 1e-6)


def test_spectrum_is_periodic_in_t():
    chain = honeycomb(-1, 2, 0.2, mass=0.5)
    first, last = (edge_states(chain, 1, t) for t in (0.25, 1.25))
    assert last == pytest.approx(first, abs=1e-6)


def test_values_of_the_article():
    # Computed with the initial code, with the matrices of the supercells.
    zigzag = edge_states(honeycomb(0, 1, 1 / 6), 1, 0)
    assert zigzag[:3] == pytest.approx([-0.5431, 0.2567, 2.8443], abs=1e-4)
    armchair = edge_states(honeycomb(-1, 1, 1 / 6), 1, 0)
    assert armchair[:4] == pytest.approx([-0.4459, -0.0548, 0.3998, 2.9124], abs=2e-4)


def test_decoupled_chain():
    # For k = 1/2, the zigzag chain is made of dimers with energies -1 and 1, moved by the wall.
    values = edge_states(honeycomb(0, 1, 0.5), 1, 0.4)
    period = np.sqrt(3) / 2
    # The atoms 2 and 1 of a dimer are at the positions x and x + 2/3 (in periods).
    x = period * (np.arange(-60, 1)[:, None] + np.array([-1 / 3, 1 / 3]) - 0.4)
    wall = np.maximum(-x, 0)
    mean, half = wall.mean(axis=1), (wall[:, 0] - wall[:, 1]) / 2
    exact = np.concatenate([mean + np.hypot(1, half), mean - np.hypot(1, half)])
    exact = np.sort(exact[(exact < 4) & (np.abs(np.abs(exact) - 1) > 1e-6)])
    assert values == pytest.approx(exact, abs=1e-6)
