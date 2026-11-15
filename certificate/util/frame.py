"""Certify the image frame using real interval evaluation and quadrature.

Real trapezoidal sums choose a Fourier polynomial G. Midpoint values and
real derivative bounds certify Gamma-G and its first two derivatives on
closed panels. The same bounds certify the Fourier coefficient integrals
with the composite trapezoidal remainder; G is integrated exactly.

See eqn:frame-Fourier and DLMF 3.5.3 (https://dlmf.nist.gov/3.5.E3).
"""

from math import comb

import numpy as np
from flint import acb, arb

from . import fourier
from .arithmetic import cross, norm, upper
from .boundary import _normalized_derivatives


def _real_samples(P, samples):
    """Evaluate a real vector polynomial by Arb's normalised inverse DFT.

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3).
        samples: Number of equally spaced nodes, greater than 2*M.

    Returns:
        Arb array of shape (b, samples, 3), enclosing P at theta=2*pi*j/samples.
    """
    degree = fourier.degree(P)
    assert samples > 2*degree
    values = np.empty((len(P), samples, 3), dtype=object)
    for k in range(len(P)):
        for component in range(3):
            coefficients = [acb(0) for _ in range(samples)]
            for n in range(-degree, degree+1):
                coefficients[n % samples] = P[k, degree+n, component]
            transform = acb.dft(coefficients, inverse=True)
            for j, value in enumerate(transform):
                # The exact samples are real by conjugate symmetry.
                assert value.imag.contains(0)
                values[k, j, component] = samples*value.real
    return values


def _sampled_coefficients(P, samples, degree):
    """Compute periodic trapezoidal sums for the coefficients of the frame
    Gamma (the 3x2 matrix Gamma is computed from  the Fourier polynomial P).

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3).
        samples: Number of equally spaced nodes, greater than 2*max(M, degree).
        degree: Largest Fourier frequency to compute.

    Returns:
        Acb array of shape (b, 2*degree+1, 3, 2). Entries enclose quadrature
        sums, including rounding errors but excluding quadrature errors.
    """
    assert samples > 2*max(fourier.degree(P), degree)

    # Operations in physical space (on point samples)
    p = _real_samples(P, samples)
    p_prime = _real_samples(fourier.differentiate(P), samples)
    values = np.empty((len(P), samples, 3, 2), dtype=object)
    for k in range(len(P)):
        for j in range(samples):
            a = cross(p[k, j], p_prime[k, j])
            p_squared = sum(x*x for x in p[k, j])
            a_squared = sum(x*x for x in a)
            assert p_squared > 0 and a_squared > 0
            gamma, n = p[k, j]/p_squared.sqrt(), a/a_squared.sqrt()
            values[k, j, :, 0] = n
            values[k, j, :, 1] = cross(n, gamma)

    # Apply DFT to recover Fourier coefficients up to specified degree
    # from physical space data (point samples)
    coefficients = np.empty((len(P), 2*degree+1, 3, 2), dtype=object)
    for k in range(len(P)):
        for component, column in np.ndindex(3, 2):
            transform = acb.dft(values[k, :, component, column].tolist())
            for n in range(degree+1):
                value = transform[n]/samples
                if n == 0:
                    assert value.imag.contains(0)
                    value = acb(value.real)
                coefficients[k, degree+n, component, column] = value
                coefficients[k, degree-n, component, column] = value.conjugate()
    return coefficients


class _FrameDerivatives:
    """Precompute Fourier polynomials needed to differentiate the real frame.

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3), defining gamma0=P/|P|
            and the frame with columns n and n cross gamma0,
            where n=(P cross P')/|P cross P'|.

    See eqn:frame-Fourier.
    """

    def __init__(self, P):
        A = fourier.cross(P, fourier.differentiate(P))
        self.polynomials = [[fourier.differentiate(f, j) for j in range(4)]
                            for f in (P, fourier.dot(P, P), A, fourier.dot(A, A))]
        self.circles = len(P)

    def evaluate(self, theta, order):
        """Enclose the frame and its real derivatives on an angular interval.

        Args:
            theta: Arb point or interval in radians.
            order: Highest derivative order, either 2 or 3.

        Returns:
            A list of length order+1. Entry j is an Arb array of shape
            (b, 3, 2), enclosing the ordinary j-th derivative of Gamma.
            Evaluation must certify positive squared denominators.
        """
        assert order in (2, 3)
        p, s, a, t = [[fourier.evaluate(f, theta) for f in row[:order+1]]
                      for row in self.polynomials]
        result = [np.empty((self.circles, 3, 2), dtype=object)
                  for _ in range(order+1)]
        for k in range(self.circles):
            gamma = _normalized_derivatives([v[k] for v in p], [v[k] for v in s])
            n = _normalized_derivatives([v[k] for v in a], [v[k] for v in t])
            for j in range(order+1):
                result[j][k, :, 0] = n[j]
                result[j][k, :, 1] = sum(
                    (comb(j, l)*cross(n[l], gamma[j-l]) for l in range(j+1)),
                    np.full(3, arb(0), dtype=object))
        return result


def _frame_errors(P, G, subdivisions):
    """Bound norms of Gamma-G and its first two derivatives on real panels.

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3), defining Gamma.
        G: Acb Fourier array of shape (b, 2*N+1, 3, 2).
        subdivisions: Positive number of equal closed panels per circle.

    Returns:
        Two Arb upper-bound arrays (derivative_L2, derivative_Linf), each
        of shape (b, 3). Entry (k, j) bounds the norm of (Gamma-G)^(j) on
        circle k, for j=0,1,2, using Frobenius component norms.

    For R=Gamma-G, the mean value inequality on each panel gives
    sup|R^(j)| <= |R^(j)(midpoint)| + half_width*sup|R^(j+1)|.
    Squared panel bounds are integrated to obtain the L2 bounds.
    """
    assert subdivisions > 0
    prepared = _FrameDerivatives(P)
    derivatives = [fourier.differentiate(G, j) for j in range(4)]
    integrals = np.full((len(P), 3), arb(0), dtype=object)
    suprema = np.full((len(P), 3), arb(0), dtype=object)
    width, half = 2*arb.pi()/subdivisions, arb.pi()/subdivisions
    for panel in range(subdivisions):
        midpoint = (2*panel+1)*arb.pi()/subdivisions
        interval = arb(midpoint, half)
        frame = prepared.evaluate(interval, 3)
        centre = prepared.evaluate(midpoint, 2)
        residual = [frame[j]-fourier.evaluate(derivatives[j], interval)
                    for j in range(4)]
        residual_mid = [centre[j]-fourier.evaluate(derivatives[j], midpoint)
                        for j in range(3)]
        for k in range(len(P)):
            residual_norms = [norm(v[k]) for v in residual]
            for j in range(3):
                bound = min(residual_norms[j], upper(
                    norm(residual_mid[j][k])+half*residual_norms[j+1]))
                integrals[k, j] += width*bound**2
                suprema[k, j] = max(suprema[k, j], bound)
    return np.asarray([[upper(v.sqrt()) for v in row]
                       for row in integrals], dtype=object), suprema


def frame_approximation(P, N, samples, *, coefficient_degree, subdivisions):
    """Enclose frame coefficients and certify a Fourier polynomial G.

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3), defining Gamma.
        N: Degree of G, with 0 <= N <= coefficient_degree.
        samples: Number of real trapezoidal nodes, greater than both 2*M
            and 2*coefficient_degree.
        coefficient_degree: Largest frequency whose exact frame coefficient
            is enclosed.
        subdivisions: Number of real panels used to bound Gamma-G and its
            derivatives. This is independent of the quadrature node count.

    Returns:
        A dictionary containing:
        G: Acb array of exact midpoint coefficients, shape (b, 2*N+1, 3, 2).
        coefficients: Acb enclosures of the exact Gamma coefficients, shape
            (b, 2*coefficient_degree+1, 3, 2), including quadrature errors.
        derivative_L2: Arb upper bounds for Gamma-G and its first two
            derivatives, shape (b, 3). H2 squares use weights 1,2,1.

    See eqn:frame-Fourier and DLMF 3.5.3 (https://dlmf.nist.gov/3.5.E3).
    """
    assert 0 <= N <= coefficient_degree
    assert samples > 2*max(fourier.degree(P), coefficient_degree)
    assert subdivisions > 0
    coefficients = _sampled_coefficients(P, samples, coefficient_degree)
    G = np.empty((len(P), 2*N+1, 3, 2), dtype=object)
    for k in range(len(P)):
        for n in range(N+1):
            for component, column in np.ndindex(3, 2):
                value = coefficients[k, coefficient_degree+n, component, column].mid()
                G[k, N+n, component, column] = value
                G[k, N-n, component, column] = value.conjugate()
    L2, Linf = _frame_errors(P, G, subdivisions)

    # samples > N+coefficient_degree makes quadrature exact for G*exp(-in*theta).
    # Apply the normalised trapezoidal remainder to (Gamma-G)*exp(-in*theta):
    # h^2/12 * (||R''||_inf + 2*n*||R'||_inf + n^2*||R||_inf).
    factor = (2*arb.pi()/samples)**2/12
    for k in range(len(P)):
        for n in range(coefficient_degree+1):
            radius = upper(factor*(Linf[k, 2]+2*n*Linf[k, 1]+n*n*Linf[k, 0]))
            for component, column in np.ndindex(3, 2):
                value = coefficients[k, coefficient_degree+n, component, column]
                value = acb(arb(value.real, radius),
                            arb(0) if n == 0 else arb(value.imag, radius))
                coefficients[k, coefficient_degree+n, component, column] = value
                coefficients[k, coefficient_degree-n, component, column] = value.conjugate()
    return {"G": G, "coefficients": coefficients, "derivative_L2": L2}


def basis_errors(frame, circle, frequency):
    """L2 derivative errors for Gamma times one normalised real basis vector."""
    errors = frame["derivative_L2"][circle]
    factor = 1/(arb.pi()*(2 if frequency == 0 else 1)).sqrt()
    return np.asarray([upper(factor*sum((comb(j, l)*frequency**l*errors[j-l]
                                       for l in range(j+1)), arb(0)))
                       for j in range(3)], dtype=object)
