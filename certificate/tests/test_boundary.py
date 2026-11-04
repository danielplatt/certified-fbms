"""Check interval boundary bounds against the exactly normalized unit circle."""

import numpy as np
import pytest
from flint import acb, arb, ctx

from certificate.util import boundary, fourier


@pytest.mark.parametrize("varying_length", [False, True])
def test_circle_derivative_bounds(varying_length):
    with ctx.workprec(128):
        P = np.full((1, 3, 3), acb(0), dtype=object)
        P[0, 0, 0] = P[0, 2, 0] = acb(arb(1)/2)
        P[0, 0, 1], P[0, 2, 1] = acb(0, arb(1)/2), acb(0, -arb(1)/2)
        if varying_length:
            # P=(1+cos(theta)/10)(cos(theta),sin(theta),0) has the same gamma.
            scale = np.asarray([[acb(arb(1)/20), acb(1), acb(arb(1)/20)]],
                               dtype=object)
            P = fourier.scalar_times(scale, P)
        result = boundary.boundary_bounds(P, 128)
        length = (2*arb.pi()).sqrt()
        expected = {
            "Gamma_prime_Linf": arb(1), "Gamma_second_Linf": arb(1),
            "Gamma_second_L2_max": length, "Gamma_prime_L2": length,
            "gamma_prime_Linf": arb(1), "gamma_prime_H2": 2*length,
            "gamma_derivative_L2": np.asarray([[length]*4], dtype=object),
            "Gamma_derivative_L2": np.asarray(
                [[arb(2).sqrt()*length, length, length]], dtype=object),
        }
        for name, exact in expected.items():
            assert np.shape(result[name]) == np.shape(exact)
            for bound, value in zip(np.asarray(result[name]).flat, np.asarray(exact).flat):
                assert value <= bound < arb("1.2")*value
        bound = boundary.Gamma_prime_bound(P, 128)
        assert 1 <= bound < arb("1.2")
        assert bound == result["Gamma_prime_Linf"]


@pytest.mark.parametrize("constant", [0, 1])
@pytest.mark.parametrize("compute", [boundary.Gamma_prime_bound, boundary.boundary_bounds])
def test_degenerate_boundary_is_rejected(constant, compute):
    P = np.full((1, 1, 3), acb(0), dtype=object)
    P[0, 0, 0] = acb(constant)
    with pytest.raises(AssertionError):
        compute(P, 8)
