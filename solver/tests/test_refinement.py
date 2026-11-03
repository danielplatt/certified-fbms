"""Regression checks for refinement precision, mode ordering and saved inputs."""

from decimal import Decimal
import json
from pathlib import Path
import sys

from flint import arb, ctx
import jax
import numpy as np
import pytest
from scipy.linalg import lu_factor


SOLVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLVER))
import refinement
from solver import newton_context


def arb_array(values):
    values = np.asarray(values)
    return np.array([arb(float(x)) for x in values.ravel()], dtype=object).reshape(values.shape)


def test_serialization_preserves_384_bit_values(tmp_path):
    with ctx.workprec(384):
        points = arb_array([[0, 0, 1], [1, 0, 0]])
        frames = arb_array([[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]]])
        radii = np.array([arb("0.17"), arb("0.23")], dtype=object)
        coefficients = np.full((2, 5, 3), arb(0), dtype=object)
        coefficients[0, 0, 0] = arb(1) + arb(2) ** -300
        coefficients[1, 4, 2] = -arb(2) ** -310
        state = points, radii, frames, coefficients
        archive, candidate = tmp_path / "state.npz", tmp_path / "candidate.json"
        refinement.save_state(archive, state)
        refinement.export_candidate(candidate, state)
        loaded = refinement.load_state(archive)
        for expected, actual in zip(state, loaded):
            assert expected.shape == actual.shape
            assert all(abs(x - y).abs_upper() < arb(2) ** -370
                       for x, y in zip(expected.ravel(), actual.ravel()))
        assert loaded[3][0, 0, 0] - 1 > 0
        assert loaded[3][1, 4, 2] < 0
        data = json.loads(candidate.read_text())
        with np.load(archive) as saved:
            for npz_key, json_key in zip(("points", "alpha", "frames", "coefficients"),
                                         ("points", "r", "frames", "coefficients")):
                assert saved[npz_key].dtype.kind == "U"
                np.testing.assert_array_equal(saved[npz_key], np.asarray(data[json_key]))


@pytest.mark.parametrize("low_degree, selected", [
    (1, [0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 28, 29, 30, 31]),
    (3, list(range(32))),
])
def test_low_lu_correction_uses_each_circles_low_modes(low_degree, selected):
    # Two circles, degree three, then four remaining variables. The coupled
    # block includes low modes from both circles and all remaining variables.
    random = np.random.default_rng(1904)
    block = random.normal(size=(len(selected), len(selected)))
    block = block.T @ block + np.eye(len(selected))
    operator = np.eye(32)
    operator[np.ix_(selected, selected)] = block
    expected = np.linspace(-.7, .9, 32)
    residual = arb_array(-operator @ expected)
    actual = refinement.correction_with_low_lu(
        residual, lu_factor(block), circles=2, low_degree=low_degree, degree=3
    )
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected,
                               rtol=2e-13, atol=2e-13)


def test_context_expansion_preserves_the_original_gauge():
    with jax.enable_x64(True), ctx.workprec(160):
        points = np.array([[.3, -.1, .9], [.8, .2, -.2],
                           [-.2, .85, .3], [-.6, -.5, -.4]])
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        first = np.eye(3)[np.argmin(np.abs(points), axis=1)]
        first -= points * np.sum(first * points, axis=1, keepdims=True)
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        frames = np.stack((first, np.cross(points, first)), axis=1)
        radii, beta = np.array([.17, .23, .19, .12]), np.array([.4, .5, .6, .45])
        coefficients = np.zeros((4, 3, 3))
        coefficients[:, 0] = points
        state = points, radii, frames, coefficients
        _, low, _ = newton_context(state, beta, degree=1, storage=1,
                                  dtn_degree=1, samples=12)
        moved = tuple(np.roll(x, 1, axis=0) for x in state)
        _, fresh, _ = newton_context(moved, np.roll(beta, 1), degree=1, storage=1,
                                    dtn_degree=1, samples=12)
        assert not np.array_equal(low[3], fresh[3])
        moved = tuple(map(arb_array, moved))
        expanded, high = refinement._extended_context(
            moved, low, degree=3, storage=5, dtn_degree=4, samples=24
        )
        np.testing.assert_array_equal(high[3], low[3])
        for actual, expected in zip(high[4][1:], low[4][1:]):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(expanded[3][:, :3], moved[3])
        assert expanded[3].shape == (4, 11, 3)
        assert all(x == 0 for x in expanded[3][:, 3:].ravel())


def test_recovered_degree64_data_matches_exact_certificate_input():
    root = SOLVER.parent
    certificate = root / "certificate"
    candidate = json.loads((certificate / "input_data/b61_candidate.json").read_text())
    with np.load(SOLVER / "data/b61/solution_arb.npz") as saved:
        assert saved["coefficients"].shape == (61, 129, 3)
        for npz_key, json_key in zip(("points", "alpha", "frames", "coefficients"),
                                     ("points", "r", "frames", "coefficients")):
            actual, expected = saved[npz_key], np.asarray(candidate[json_key])
            assert actual.shape == expected.shape
            assert actual.dtype.kind == "U"
            assert all(Decimal(x) == Decimal(y)
                       for x, y in zip(actual.ravel(), expected.ravel()))




@pytest.mark.parametrize("budgets, initial, tolerance, fails", [
    ((1,), "1", "1e-50", False),       # The last allowed update reaches the root.
    ((0, 1), "1", "1e-50", False),    # Intermediate stages need not converge.
    ((0,), "1", "1e-50", True),
    ((0,), "1e-50", "1e-50", True),   # The final inequality is strict.
    ((0,), "nan", "1e-50", True),
    ((0,), "1", None, False),         # Fixed-iteration runs keep their old behaviour.
])
def test_refinement_checks_the_final_residual(monkeypatch, budgets, initial, tolerance, fails):
    # A scalar linear equation isolates the stopping rule without constructing
    # an expensive geometric Jacobian. The actual low-LU correction is used.
    state = (np.zeros((1, 3)), np.ones(1), np.zeros((1, 2, 3)),
             np.array([[[arb(initial), arb(0), arb(0)]]], dtype=object))
    released = []

    def prepare(state, beta, *, degree, storage, dtn_degree, samples, jacobian_dtn_degree):
        scales = np.ones((1, 1, 2)), np.empty(0), np.ones(3)
        context = (np.ones((samples, 1)), None, None, np.empty(0, dtype=int),
                   scales, dtn_degree)
        return state, context, lu_factor(np.eye(5))

    def residual(state, context):
        return np.array([state[3][0, 0, 0], *([arb(0)] * 4)], dtype=object)

    def update(state, correction, context):
        coefficients = state[3].copy()
        coefficients[0, 0, 0] += correction[0]
        return *state[:3], coefficients

    monkeypatch.setattr(refinement, "prepare_context", prepare)
    monkeypatch.setattr(refinement, "high_precision_residual", residual)
    monkeypatch.setattr(refinement, "update_state", update)
    monkeypatch.setattr(refinement.jax, "clear_caches", lambda: released.append(True))
    stages = tuple((0, 0, 0, 4, iterations) for iterations in budgets)
    if fails:
        with pytest.raises(RuntimeError, match="did not reach residual tolerance"):
            refinement.refine(state, None, stages=stages, tolerance=tolerance)
    else:
        result = refinement.refine(state, None, stages=stages, tolerance=tolerance)
        assert result[3][0, 0, 0] == (arb(0) if sum(budgets) else arb(initial))
    assert len(released) == len(stages)
