"""Fourier bounds for the scalar spectral weight in Section 6.1."""

import numpy as np
from flint import arb

from certificate.bounds.linear import HighColumnNorms, local_basis, real_coefficients
from certificate.util import fourier
from certificate.util.appendix_bounds import dtn_polynomial
from certificate.util.arithmetic import upper
from certificate.util.mfs import mfs_fourier_coefficients


def weight_polynomial(c0, P, field, degree):
    """Compute p = P dot h_tilde from the candidate's base MFS field."""
    mfs = mfs_fourier_coefficients(c0, field, degree)
    return fourier.dot(P, dtn_polynomial(P, mfs))


def weight_estimates(speed_squared, p, N, omega, epsilon_gamma):
    """Enclose low multiplication blocks, the weight error, and the high/low coupling."""
    if not omega > 0 or not epsilon_gamma >= 0:
        raise ValueError("Expected a positive collar width and nonnegative error.")
    squared_difference = fourier.add(speed_squared, -fourier.product(p, p))
    numerator = fourier.coefficient_l1(squared_difference)
    # For p > 0 use |P'|+p >= p. Otherwise first bound ||P'|-|p||.
    lower = [value.lower() for value in fourier.circle_lower_bounds(p)]
    difference = max(upper(error / minimum if minimum > 0 else error.sqrt() - 2 * minimum)
                     for error, minimum in zip(numerator, lower))
    epsilon_spec = upper(epsilon_gamma + difference)

    # Multiplication acts separately on each circle, so take the largest block norm.
    basis, _ = local_basis(N)
    matrices = np.empty((len(p), len(basis), len(basis)), dtype=object)
    coupling = arb(0)
    for k in range(len(p)):
        high = HighColumnNorms(N)
        for j, v in enumerate(basis):
            column = fourier.product(p[k:k+1], v)[:, :, None]
            matrices[k, :, j] = real_coefficients(column, N).entries()
            high.add(column, arb(0))
        coupling = max(coupling, high.bounds()["B_bound"])

    dtn_coupling = upper((-omega * (N + 1) / 2).exp() / omega)
    return matrices, {
        "speed_weight_difference_upper": difference,
        "epsilon_spec_upper": epsilon_spec,
        "weight_coupling_upper": coupling,
        "DtN_coupling_upper": dtn_coupling,
        "m_N_upper": upper(dtn_coupling + coupling + epsilon_spec),
    }
