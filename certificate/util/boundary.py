"""Bounds for the normalized Fourier boundary and its image frame."""

from math import comb

import numpy as np
from flint import arb

from .arithmetic import cross, norm, upper
from . import fourier


def Gamma_prime_bound(P, subdivisions):
    """Bound ||Gamma'||_infinity in prop:boundary-projection, Frobenius norm.

    Each full circle is covered by `subdivisions` closed real Arb intervals.
    For A=P cross P', B=P cross P'', n=A/|A|, gamma=P/|P|, evaluate
      n' = B/|A| - A(A.B)/|A|^3,
      Gamma' = (n', n' cross gamma + n cross gamma').
    Polynomial products are formed before evaluation to preserve cancellation.
    All interval lengths must be strictly positive; otherwise the cover fails.
    """
    assert subdivisions > 0
    P_prime = fourier.differentiate(P)
    A = fourier.cross(P, P_prime)
    B = fourier.cross(P, fourier.differentiate(P, 2))
    polynomials = (P, P_prime, A, B, fourier.dot(P, P),
                   fourier.dot(P, P_prime), fourier.dot(A, A), fourier.dot(A, B))
    bound = arb(0)
    for j in range(subdivisions):
        theta = arb((2 * j + 1) * arb.pi() / subdivisions,
                    arb.pi() / subdivisions)
        values = [fourier.evaluate(f, theta) for f in polynomials]
        assert all(x.is_finite() for value in values for x in value.flat)
        for p, p_prime, a, b, s, s_prime_half, t, t_prime_half in zip(*values):
            assert s > 0 and t > 0
            inverse_length = 1 / s.sqrt()
            inverse_length_prime = -s_prime_half / (s * s.sqrt())
            n = a / t.sqrt()
            n_prime = b / t.sqrt() - a * t_prime_half / (t * t.sqrt())
            gamma = inverse_length * p
            gamma_prime = inverse_length * p_prime + inverse_length_prime * p
            frame_prime = np.stack((n_prime, cross(n_prime, gamma)
                                    + cross(n, gamma_prime)))
            assert all(x.is_finite() for x in frame_prime.flat)
            bound = max(bound, norm(frame_prime))
    return bound


def _normalized_derivatives(v, s):
    """Derivatives of v/sqrt(s), where s=|v|^2, through order two or three.

    The entries are ordinary derivatives, not Taylor coefficients. Squared
    lengths and their derivatives are formed as Fourier polynomials before
    interval evaluation, preserving cancellations in these denominators.
    """
    assert len(v) == len(s) and len(v) in (3, 4) and s[0] > 0
    inverse = 1 / s[0].sqrt()
    derivatives = [inverse,
                   -s[1] * inverse**3 / 2,
                   3 * s[1] * s[1] * inverse**5 / 4 - s[2] * inverse**3 / 2]
    if len(v) == 4:
        derivatives.append(-15 * s[1] * s[1] * s[1] * inverse**7 / 8
                           + 9 * s[1] * s[2] * inverse**5 / 4
                           - s[3] * inverse**3 / 2)
    return [sum((comb(j, l) * derivatives[l] * v[j-l]
                 for l in range(j+1)), np.full(3, arb(0), dtype=object))
            for j in range(len(v))]


def boundary_bounds(P, subdivisions):
    """Interval bounds used in the high block and the a priori estimate.

    Cover each circle by closed real intervals. On each interval evaluate
    gamma=P/|P| through derivative three and Gamma=(n,n cross gamma),
    n=(P cross P')/|P cross P'|, through derivative two. Integrating the
    panelwise norm ceilings gives L2 bounds, with Frobenius frame norms.
    Per-circle derivative_L2 arrays are ordered by derivative, starting at 0.
    """
    assert subdivisions > 0
    A = fourier.cross(P, fourier.differentiate(P))
    squared_P, squared_A = fourier.dot(P, P), fourier.dot(A, A)
    polynomials = [[fourier.differentiate(f, j) for j in range(order+1)]
                   for f, order in ((P, 3), (squared_P, 3), (A, 2), (squared_A, 2))]
    gamma_sup = np.full((len(P), 4), arb(0), dtype=object)
    Gamma_sup = np.full((len(P), 3), arb(0), dtype=object)
    gamma_integrals = np.full((len(P), 4), arb(0), dtype=object)
    Gamma_integrals = np.full((len(P), 3), arb(0), dtype=object)
    width = 2 * arb.pi() / subdivisions
    for panel in range(subdivisions):
        theta = arb((2 * panel + 1) * arb.pi() / subdivisions,
                    arb.pi() / subdivisions)
        p, s, a, t = [[fourier.evaluate(f, theta) for f in derivatives]
                      for derivatives in polynomials]
        for k in range(len(P)):
            gamma = _normalized_derivatives([f[k] for f in p], [f[k] for f in s])
            n = _normalized_derivatives([f[k] for f in a], [f[k] for f in t])
            Gamma = [np.stack((n[j], sum((comb(j, l) * cross(n[l], gamma[j-l])
                                         for l in range(j+1)),
                                        np.full(3, arb(0), dtype=object))))
                     for j in range(3)]
            for derivatives, suprema, integrals in (
                    (gamma, gamma_sup, gamma_integrals),
                    (Gamma, Gamma_sup, Gamma_integrals)):
                for j, value in enumerate(derivatives):
                    ceiling = norm(value)
                    suprema[k, j] = max(suprema[k, j], ceiling)
                    integrals[k, j] += width * ceiling**2
    gamma_L2 = np.asarray([[upper(x.sqrt()) for x in row] for row in gamma_integrals],
                          dtype=object)
    Gamma_L2 = np.asarray([[upper(x.sqrt()) for x in row] for row in Gamma_integrals],
                          dtype=object)
    return {
        "Gamma_prime_Linf": max(Gamma_sup[:, 1]),
        "Gamma_second_Linf": max(Gamma_sup[:, 2]),
        "Gamma_second_L2_max": max(Gamma_L2[:, 2]),
        "Gamma_prime_L2": norm(Gamma_L2[:, 1]),
        "gamma_prime_Linf": max(gamma_sup[:, 1]),
        "gamma_prime_H2": upper(sum((row[1] + 2*row[2] + row[3]
                                      for row in gamma_integrals), arb(0)).sqrt()),
        "gamma_derivative_L2": gamma_L2,
        "Gamma_derivative_L2": Gamma_L2,
    }
