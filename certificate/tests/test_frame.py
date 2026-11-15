"""Check real frame certification against exactly known circle frames."""

import numpy as np
import pytest
from flint import acb, arb, ctx

from certificate.util import fourier
from certificate.util.frame import (
    _FrameDerivatives, _frame_errors, frame_approximation,
)


def circle(varying_length=False):
    """Return P and its exact frame (e3, (-sin(theta), cos(theta), 0))."""
    P = np.full((1, 3, 3), acb(0), dtype=object)
    half = arb(1)/2
    P[0, 0, 0] = P[0, 2, 0] = acb(half)
    P[0, 0, 1], P[0, 2, 1] = acb(0, half), acb(0, -half)
    if varying_length:
        scale = np.asarray([[acb(arb(1)/20), acb(1), acb(arb(1)/20)]],
                           dtype=object)
        P = fourier.scalar_times(scale, P)
    G = np.full((1, 3, 3, 2), acb(0), dtype=object)
    G[0, 1, 2, 0] = acb(1)
    G[0, 0, 0, 1], G[0, 2, 0, 1] = acb(0, -half), acb(0, half)
    G[0, 0, 1, 1] = G[0, 2, 1, 1] = acb(half)
    return P, G


@pytest.mark.parametrize("varying_length", [False, True])
def test_real_frame_derivatives_match_exact_circle(varying_length):
    with ctx.workprec(160):
        P, exact = circle(varying_length)
        frame = _FrameDerivatives(P)
        for theta in (arb(0), arb("0.37"), arb.pi()/2):
            derivatives = frame.evaluate(theta, 3)
            assert len(derivatives) == 4
            for j, computed in enumerate(derivatives):
                expected = fourier.evaluate(fourier.differentiate(exact, j), theta)
                assert computed.shape == (1, 3, 2)
                assert all(a.overlaps(b) for a, b in zip(computed.flat, expected.flat))


@pytest.mark.parametrize("varying_length", [False, True])
def test_frame_errors_bound_known_nonzero_derivative_errors(varying_length):
    with ctx.workprec(160):
        P, exact = circle(varying_length)
        G = fourier.pad(exact, 2)
        amplitude = arb(1)/8
        # Gamma-G has just one nonzero entry, -amplitude*cos(2*theta).
        G[0, 0, 0, 0] += amplitude/2
        G[0, 4, 0, 0] += amplitude/2
        L2, Linf = _frame_errors(P, G, 64)
        assert L2.shape == Linf.shape == (1, 3)
        for j in range(3):
            assert L2[0, j] >= amplitude*(2**j)*arb.pi().sqrt()
            assert Linf[0, j] >= amplitude*(2**j)


@pytest.mark.parametrize("varying_length", [False, True])
def test_frame_approximation_encloses_exact_frame(varying_length):
    with ctx.workprec(160):
        P, exact = circle(varying_length)
        result = frame_approximation(P, 1, 32, coefficient_degree=4,
                                     subdivisions=64)
        assert set(result) == {"G", "coefficients", "derivative_L2"}
        assert result["G"].shape == (1, 3, 3, 2)
        assert result["derivative_L2"].shape == (1, 3)
        expected = fourier.pad(exact, 4)
        enclosed = result["coefficients"]
        assert enclosed.shape == expected.shape
        assert all(a.contains(b) for a, b in zip(enclosed.flat, expected.flat))
        assert all(value.imag == 0 for value in enclosed[:, 4].flat)
        difference = fourier.add(exact, -result["G"])
        for j in range(3):
            assert result["derivative_L2"][0, j] >= fourier.Hs_norm(
                fourier.differentiate(difference, j))
