"""Check analytic DtN assembly against sampled harmonic traces and derivatives."""

from pathlib import Path
import sys

from flint import arb, arb_mat, ctx
import jax
import jax.numpy as jnp
import numpy as np
import pytest


SOLVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLVER))
from util import DtN



@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64(True), ctx.workprec(160):
        yield


@pytest.fixture
def geometry():
    points = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])
    first = np.eye(3)[np.argmin(np.abs(points), axis=1)]
    second = np.cross(points, first)
    angles = np.array([.2, -.3, .7])[:, None]
    first = np.cos(angles) * first + np.sin(angles) * second
    frames = np.stack((first, np.cross(points, first)), axis=1)
    return tuple(map(jnp.asarray, (points, np.array([.17, .23, .19]), frames)))


def arb_array(values):
    values = np.asarray(values)
    return np.array([arb(float(x)) for x in values.ravel()], dtype=object).reshape(values.shape)


def sampled_assembly(points, alpha, frames, degree):
    """Project independently evaluated boundary functions on an oversampled grid."""
    samples = 192
    theta = 2 * jnp.pi * jnp.arange(samples) / samples
    basis = DtN.fourier_basis(theta, degree)
    blocks = [DtN._harmonic_traces(points, alpha, frames, k, theta, basis)
              for k in range(len(points))]
    size = len(points) * (2 * degree + 1)
    return tuple(jnp.stack([2 * jnp.pi / samples * (basis.T @ pair[i])
                           for pair in blocks]).reshape(size, size) for i in (0, 1))


def dense_dtn(geometry, data, degree):
    """Reference action using both dense matrices and independent linear solves."""
    circles, samples, components = data.shape
    theta = 2 * jnp.pi * jnp.arange(samples) / samples
    basis = DtN.fourier_basis(theta, degree)
    coefficients = (2 * jnp.pi / samples) * jnp.einsum("nt,bnc->btc", basis, data)
    rhs = coefficients.reshape(-1, components)
    trace, flux = DtN._assemble_dtn(*geometry, degree)
    low = (flux @ jnp.linalg.solve(trace, rhs)
           + jnp.linalg.solve(trace.T, flux.T @ rhs)) / 2
    modes = jnp.tile(jnp.concatenate((jnp.zeros(1), jnp.repeat(jnp.arange(1, degree + 1), 2))), circles)
    correction = (low - modes[:, None] * rhs).reshape(coefficients.shape)
    frequencies = jnp.abs(jnp.fft.fftfreq(samples, 1 / samples))
    principal = jnp.fft.ifft(frequencies[None, :, None] * jnp.fft.fft(data, axis=1), axis=1).real
    return principal + jnp.einsum("nt,btc->bnc", basis, correction)


def moved_geometry(geometry, parameter):
    """Move centres and radii in valid sphere charts, transporting the frames."""
    points, alpha, frames = geometry
    direction = jnp.array([[.12, -.08, .05], [-.07, .11, -.09], [.06, .04, .08]])
    displacement = parameter * direction
    moved = points + jnp.einsum("ba,bac->bc", displacement[:, :2], frames)
    moved /= jnp.linalg.norm(moved, axis=1, keepdims=True)
    axis = jnp.cross(points, moved)
    first = jnp.cross(axis[:, None], frames)
    transported = frames + first + jnp.cross(axis[:, None], first) / (
        1 + jnp.sum(points * moved, axis=1)[:, None, None]
    )
    radii = 2 * jnp.arctan(jnp.tan(alpha / 2) * jnp.exp(displacement[:, 2]))
    return moved, radii, transported


@pytest.mark.parametrize("degree", [0, 1, 4])
def test_assembly_matches_sampled_harmonic_traces(geometry, degree):
    actual = jax.jit(lambda *g: DtN._assemble_dtn(*g, degree))(*geometry)
    expected = sampled_assembly(*geometry, degree)
    for result, reference in zip(actual, expected):
        np.testing.assert_allclose(result, reference, rtol=3e-12, atol=3e-13)


@pytest.mark.parametrize("degree", [0, 1, 4])
def test_assembly_agrees_between_arithmetic_modes(geometry, degree):
    ordinary = DtN._assemble_dtn(*geometry, degree)
    precise = DtN._assemble_dtn(*map(arb_array, geometry), degree, arithmetic="arb")
    for result, reference in zip(ordinary, precise):
        np.testing.assert_allclose(result, np.asarray(reference, dtype=float),
                                   rtol=3e-13, atol=3e-14)


def test_geometry_derivatives_match_sampled_assembly(geometry):
    analytic = lambda t: DtN._assemble_dtn(*moved_geometry(geometry, t), 3)
    sampled = lambda t: sampled_assembly(*moved_geometry(geometry, t), 3)
    _, actual = jax.jit(lambda t: jax.jvp(analytic, (t,), (jnp.ones_like(t),)))(jnp.array(0.))
    _, expected = jax.jvp(sampled, (jnp.array(0.),), (jnp.array(1.),))
    for result, reference in zip(actual, expected):
        assert np.isfinite(np.asarray(result)).all()
        np.testing.assert_allclose(result, reference, rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize("vector", [False, True])
def test_dtn_agrees_between_arithmetic_modes(geometry, vector):
    theta = 2 * np.pi * np.arange(24) / 24
    data = np.array([np.cos(theta) + .2 * k * np.sin(2 * theta) + .03 * np.cos(7 * theta)
                     for k in range(1, 4)])
    if vector:
        data = np.stack((data, .4 * data + np.sin(3 * theta)), axis=-1)
    result = DtN.dtn(*geometry, data, degree=4)
    reference = DtN.dtn(*map(arb_array, geometry), arb_array(data), degree=4, arithmetic="arb")
    assert result.shape == data.shape
    np.testing.assert_allclose(result, np.asarray(reference, dtype=float),
                               rtol=3e-12, atol=3e-13)




def test_dtn_geometry_and_data_derivative(geometry):
    theta = 2 * jnp.pi * jnp.arange(24) / 24
    data = jnp.cos(theta)[None] * jnp.arange(1., 4.)[:, None]
    direction = jnp.sin(2 * theta)[None] * jnp.array([.1, -.2, .3])[:, None]
    evaluate = jax.jit(lambda t: DtN.dtn(*moved_geometry(geometry, t),
                                        data + t * direction, degree=3))
    _, derivative = jax.jvp(evaluate, (jnp.array(0.),), (jnp.array(1.),))
    step = 2e-4
    difference = (evaluate(-2 * step) - 8 * evaluate(-step)
                  + 8 * evaluate(step) - evaluate(2 * step)) / (12 * step)
    np.testing.assert_allclose(derivative, difference, rtol=2e-8, atol=2e-10)


@pytest.mark.parametrize("arithmetic", ["float64", "arb"])
@pytest.mark.parametrize("degree", [0, 3])
def test_flux_free_action_matches_dense_formula(geometry, arithmetic, degree):
    theta = 2 * np.pi * np.arange(24) / 24
    data = np.array([np.stack((np.cos(theta) + k, .2 * np.sin(5 * theta) - k), axis=-1)
                     for k in range(3)])
    expected = dense_dtn(geometry, jnp.asarray(data), degree)
    args = (*map(arb_array, geometry), arb_array(data)) if arithmetic == "arb" else (*geometry, data)
    actual = DtN.dtn(*args, degree=degree, arithmetic=arithmetic)
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=3e-12, atol=3e-13)
    _, flux = DtN._assemble_dtn(*args[:3], degree, arithmetic=arithmetic, include_flux=False)
    assert flux is None


def test_flux_free_derivative_matches_dense_formula(geometry):
    theta = 2 * jnp.pi * jnp.arange(24) / 24
    data = jnp.cos(theta)[None, :, None] * jnp.arange(1., 4.)[:, None, None]
    direction = jnp.sin(2 * theta)[None, :, None]
    evaluate = lambda t: DtN.dtn(*moved_geometry(geometry, t), data + t * direction, degree=3)
    reference = lambda t: dense_dtn(moved_geometry(geometry, t), data + t * direction, 3)
    actual = jax.jit(lambda t: jax.jvp(evaluate, (t,), (jnp.ones_like(t),)))(jnp.array(0.))
    expected = jax.jvp(reference, (jnp.array(0.),), (jnp.array(1.),))
    for result, comparison in zip(actual, expected):
        np.testing.assert_allclose(result, comparison, rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("transpose", [False, True])
def test_arb_matrix_solve_preserves_input_and_transpose(transpose):
    matrix = arb_mat([[3, 1], [2, 5]])
    rhs = arb_array(np.array([[2., -1.], [7., 4.]]))
    result = DtN.solve(matrix, rhs, transpose=transpose)
    left = matrix.transpose() if transpose else matrix
    error = left * arb_mat(result.tolist()) - arb_mat(rhs.tolist())
    assert max(float(abs(entry).upper()) for row in error.tolist() for entry in row) < 1e-40
    assert matrix == arb_mat([[3, 1], [2, 5]])


@pytest.mark.parametrize("degree", [0, 1, 4])
def test_constant_data_has_zero_flux(geometry, degree):
    result = DtN.dtn(*geometry, jnp.ones((3, 24)), degree=degree)
    np.testing.assert_allclose(result, 0, atol=2e-13)


@pytest.mark.parametrize("degree", [0, 1, 4])
def test_single_circle_has_exact_fourier_multipliers(geometry, degree):
    theta = 2 * jnp.pi * jnp.arange(24) / 24
    values = (2 + jnp.cos(theta) + .3 * jnp.sin(7 * theta))[None]
    expected = (jnp.cos(theta) + 2.1 * jnp.sin(7 * theta))[None]
    result = DtN.dtn(*(g[:1] for g in geometry), values, degree=degree)
    np.testing.assert_allclose(result, expected, rtol=2e-13, atol=2e-13)
