"""Bounds for the normalised boundary map gamma0 and its image frame."""

from math import comb

import numpy as np
from flint import arb

from .arithmetic import cross, norm, upper
from . import fourier


def Gamma_prime_bound(P, subdivisions):
    """Bound ||Gamma'||_infinity in prop:boundary-projection, Frobenius norm.

    Use the same subdivision into closed intervals on each circle component, evaluating only first derivatives.
    """
    bound = arb(0)
    for _, _, Gamma in _boundary_panels(P, subdivisions, 1, 1):
        bound = max(bound, norm(Gamma[1]))
    return bound


def _normalized_derivatives(v, s):
    """Compute derivatives of v/sqrt(s) through order one, two or three,
    given derivatives of the vector-valued v and positive scalar-valued s.

    Args:
        v: Sequence of length 2, 3 or 4. Entry j is a NumPy object array of
            shape (3,) containing Arb enclosures of the values of the j-th
            derivative of v at a given point or over a given interval. (Possibly
            computed using interval evaluation.)
        s: Sequence of the same length. Entry j is a scalar Arb enclosure of
            the values of the j-th derivative of s; s[0] must be strictly positive.
        All entries refer to the same point or interval of theta.

    Returns:
        A list of the same length as v. Entry j is a NumPy object array of
        shape (3,) containing Arb enclosures of the j-th derivative of
        v/sqrt(s).

    Index 0 denotes the function value. All derivatives are with respect to
    theta and are supplied and returned without factorial scaling: entry 2
    contains the second derivative, not half of it; entry 3 contains the
    third derivative, not one sixth of it.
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
    """(Method is a generator, i.e. can be iterated over) Generate boundary
    and frame derivative enclosures on closed intervals.

    Write gamma0=P/|P| and n=(P cross P')/|P cross P'|.

    Args:
        P: NumPy object array of Acb Fourier coefficients, shape
            (b, 2*M+1, 3), in signed modes -M,...,M, representing an
            R3-valued polynomial on each boundary circle.
        subdivisions: Positive integer number of equal closed angular
            intervals covering each circle.
        gamma_order: Highest derivative order of gamma0, either 1, 2 or 3.
        frame_order: Highest derivative order of the frame, either 1 or 2,
            and no greater than gamma_order.

    Returns:
        A generator yielding (k, gamma, Gamma) for each interval and circle:
        k: Zero-based circle index.
        gamma: List of length gamma_order+1. Entry j is a NumPy object array
            of shape (3,) enclosing the values of gamma0's j-th derivative.
        Gamma: List of length frame_order+1. Entry j is a NumPy object array
            of shape (2, 3); its rows enclose the values of the j-th
            derivatives of n and n cross gamma0, respectively. Frame vectors
            are stored as rows, transposed relative to the manuscript.
        All array entries are Arb enclosures valid throughout the interval.
        Derivatives are with respect to theta, without factorial scaling;
        index 0 gives function values.

    Each interval is visited for all b circles before the next interval,
    giving b*subdivisions yields. The interval itself is not yielded.
    Interval evaluation must certify |P|^2 > 0 and |P cross P'|^2 > 0
    on every interval; otherwise an assertion fails.
    """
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
    """Bound norms of gamma0=P/|P| and its tangent frame.

    The frame Gamma has columns n and n cross gamma0, where
    n=(P cross P')/|P cross P'|. Derivatives are with respect to theta;
    vector and frame norms use Euclidean and Frobenius norms, respectively.
    L2 and H2 norms combine all circles with measure dtheta unless a single
    circle is specified; Linfinity bounds hold uniformly over all circles.

    Args:
        P: NumPy object array of Acb Fourier coefficients, shape
            (b, 2*M+1, 3), in signed modes -M,...,M, representing an
            R3-valued polynomial on each boundary circle.
        subdivisions: Positive integer number of equal closed angular
            intervals covering each circle. Interval evaluation must certify
            |P|^2 > 0 and |P cross P'|^2 > 0 on every interval.

    Returns:
        A dictionary of Arb upper endpoints, scalar except for the arrays:
        Gamma_prime_Linf: Bound for ||Gamma'||_Linfinity.
        Gamma_second_Linf: Bound for ||Gamma''||_Linfinity.
        Gamma_second_L2_max: Bound for max_k ||Gamma_k''||_L2, taking the
            maximum of the individual circle norms.
        Gamma_prime_L2: Bound for ||Gamma'||_L2 over all circles.
        gamma_prime_Linf: Bound for ||gamma0'||_Linfinity.
        gamma_prime_H2: Bound for ||gamma0'||_H2 over all circles.
        gamma_derivative_L2: NumPy object array of shape (b, 4). Entry (k, j)
            bounds ||partial_theta^j gamma0_k||_L2 on circle k, for j=0,1,2,3.
        Gamma_derivative_L2: NumPy object array of shape (b, 3). Entry (k, j)
            bounds ||partial_theta^j Gamma_k||_L2 on circle k, for j=0,1,2.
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
