"""Bounds for the normalized Fourier boundary and its image frame."""

from math import comb

import numpy as np
from flint import arb

from .arithmetic import cross, norm, upper
from . import fourier


def Gamma_prime_bound(P, subdivisions):
    """Bound ||Gamma'||_infinity in prop:boundary-projection, Frobenius norm.

    Use the shared closed-panel cover, evaluating only first derivatives.
    """
    bound = arb(0)
    for _, _, Gamma in _boundary_panels(P, subdivisions, 1, 1):
        bound = max(bound, norm(Gamma[1]))
    return bound


def _normalized_derivatives(v, s):
    """Derivatives of v/sqrt(s), where s=|v|^2, through order one, two or three.

    The entries are ordinary derivatives, not Taylor coefficients. Squared
    lengths and their derivatives are formed as Fourier polynomials before
    interval evaluation, preserving cancellations in these denominators.
    """
    assert len(v) == len(s) and len(v) in (2, 3, 4) and s[0] > 0
    inverse = 1 / s[0].sqrt()
    derivatives = [inverse, -s[1] * inverse**3 / 2]
    if len(v) >= 3:
        derivatives.append(3 * s[1] * s[1] * inverse**5 / 4 - s[2] * inverse**3 / 2)
    if len(v) == 4:
        derivatives.append(-15 * s[1] * s[1] * s[1] * inverse**7 / 8
                           + 9 * s[1] * s[2] * inverse**5 / 4
                           - s[3] * inverse**3 / 2)
    return [sum((comb(j, l) * derivatives[l] * v[j-l]
                 for l in range(j+1)), np.full(3, arb(0), dtype=object))
            for j in range(len(v))]


def _boundary_panels(P, subdivisions, gamma_order, frame_order):
    """Yield circle index and ordinary derivatives on each closed panel."""
    assert subdivisions > 0
    assert 1 <= frame_order <= gamma_order <= 3 and frame_order <= 2
    A = fourier.cross(P, fourier.differentiate(P))
    polynomials = [[fourier.differentiate(f, j) for j in range(order+1)]
                   for f, order in ((P, gamma_order), (fourier.dot(P, P), gamma_order),
                                    (A, frame_order), (fourier.dot(A, A), frame_order))]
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
                     for j in range(frame_order+1)]
            assert all(x.is_finite() for derivative in (*gamma, *Gamma)
                       for x in derivative.flat)
            yield k, gamma, Gamma


def boundary_bounds(P, subdivisions):
    """Interval bounds used in the high block and the a priori estimate.

    Cover each circle by closed real intervals. On each interval evaluate
    gamma=P/|P| through derivative three and Gamma=(n,n cross gamma),
    n=(P cross P')/|P cross P'|, through derivative two. Integrating the
    panelwise norm ceilings gives L2 bounds, with Frobenius frame norms.
    Per-circle derivative_L2 arrays are ordered by derivative, starting at 0.
    """
    assert subdivisions > 0
    gamma_sup = np.full((len(P), 4), arb(0), dtype=object)
    Gamma_sup = np.full((len(P), 3), arb(0), dtype=object)
    gamma_integrals = np.full((len(P), 4), arb(0), dtype=object)
    Gamma_integrals = np.full((len(P), 3), arb(0), dtype=object)
    width = 2 * arb.pi() / subdivisions
    for k, gamma, Gamma in _boundary_panels(P, subdivisions, 3, 2):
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
