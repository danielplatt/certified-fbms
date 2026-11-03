"""Rigorous Fourier quadrature of the explicit image frame.

Arb's DFT evaluates P and P' on a real equispaced grid and then applies the
periodic trapezoidal rule to Gamma=(n,n cross gamma), where gamma=P/|P|
and n=(P cross P')/|P cross P'|. All arithmetic, including both DFTs, is
interval arithmetic; there is no numerical Fourier proposal.

The quadrature error is certified on a complex strip |Im(theta)|<=width.
Coefficient sums prove Re(P.P)>0 and Re((P cross P').(P cross P'))>0
throughout that strip. Thus the positive square roots extend analytically.
If ||Gamma||_F<=M there, its Fourier coefficients satisfy
||Gamma_hat(n)||_F<=M exp(-width*|n|). The trapezoidal coefficient error is
at most M*(exp(-width*(samples-n))+exp(-width*(samples+n))) /
(1-exp(-width*samples)). This is the sum of all aliased Fourier modes.

G is the midpoint polynomial of the enclosed coefficients through degree N.
Its errors include coefficient radii, all computed omitted coefficients,
and the analytic tail beyond coefficient_degree. The latter is summed
explicitly, including the derivative weights, rather than sampled.
"""

from math import comb

import numpy as np
from flint import acb, arb

from . import fourier
from .arithmetic import cross, norm, upper


def _strip_bounds(P, width):
    """Per-circle analytic Frobenius bounds and positive square-root margins."""
    A = fourier.cross(P, fourier.differentiate(P))
    second = fourier.cross(A, P)
    squared_lengths = (fourier.dot(P, P), fourier.dot(A, A))

    def weighted_sum(f, k, omit_constant=False):
        degree = fourier.degree(f)
        return sum((norm(value)*(width*abs(n)).exp()
                    for n, value in zip(range(-degree, degree+1), f[k])
                    if not omit_constant or n), arb(0))

    margins, bounds = [], []
    for k in range(len(P)):
        lower = [(f[k, fourier.degree(f)].real-weighted_sum(f, k, True)).lower()
                 for f in squared_lengths]
        assert all(value > 0 for value in lower)
        margins.append(lower)
        bounds.append(upper((weighted_sum(A, k)**2/lower[1]
                             + weighted_sum(second, k)**2/(lower[0]*lower[1])).sqrt()))
    return np.asarray(bounds, dtype=object), np.asarray(margins, dtype=object)


def _real_samples(P, samples):
    """Evaluate a real vector polynomial by Arb's normalized inverse DFT."""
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


def _geometric_tail(degree, order, ratio):
    """Sum n**order * ratio**n over n>degree, for orders zero through four."""
    assert 0 <= order <= 4
    r = ratio
    moments = [1/(1-r), r/(1-r)**2, r*(1+r)/(1-r)**3,
               r*(1+4*r+r*r)/(1-r)**4,
               r*(1+11*r+11*r*r+r**3)/(1-r)**5]
    first = degree+1
    return r**first*sum((comb(order, j)*first**(order-j)*moments[j]
                         for j in range(order+1)), arb(0))


def frame_approximation(P, N, samples=1024, *, coefficient_degree=None,
                        strip_width="0.25"):
    """Enclose Gamma coefficients by quadrature and certify a polynomial G.

    `coefficients` encloses the exact frame coefficients, independently of G,
    through `coefficient_degree` (default samples//4). Both arrays use shape
    (circle, signed Fourier mode, ambient component, frame column).
    `derivative_L2` and `derivative_Linf` bound Gamma-G per circle and order
    0,1,2, with Frobenius component norms. H2 squares have weights 1,2,1.

    strip_width is a fixed positive hyperparameter. A failed positivity
    assertion means that the chosen strip is too wide for this certificate.
    The analytic strip is only a quadrature/tail certificate, not a change
    to the real boundary or the manuscript's Sobolev spaces.
    """
    if coefficient_degree is None:
        coefficient_degree = samples//4
    assert 0 <= N <= coefficient_degree and samples > 2*coefficient_degree
    width = arb(strip_width).lower()
    assert width > 0
    strip_bound, strip_margins = _strip_bounds(P, width)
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

    degree = coefficient_degree
    coefficients = np.empty((len(P), 2*degree+1, 3, 2), dtype=object)
    alias_errors = np.empty((len(P), degree+1), dtype=object)
    for k in range(len(P)):
        for n in range(degree+1):
            alias_errors[k, n] = upper(strip_bound[k]*(
                (-width*(samples-n)).exp()+(-width*(samples+n)).exp())
                /(1-(-width*samples).exp()))
        for component, column in np.ndindex(3, 2):
            transform = acb.dft(values[k, :, component, column].tolist())
            for n in range(degree+1):
                value = transform[n]/samples
                radius = alias_errors[k, n]
                value = acb(arb(value.real, radius),
                            arb(0) if n == 0 else arb(value.imag, radius))
                coefficients[k, degree+n, component, column] = value
                coefficients[k, degree-n, component, column] = value.conjugate()

    G = np.empty((len(P), 2*N+1, 3, 2), dtype=object)
    for k in range(len(P)):
        for n in range(N+1):
            for component, column in np.ndindex(3, 2):
                value = coefficients[k, degree+n, component, column].mid()
                G[k, N+n, component, column] = value
                G[k, N-n, component, column] = value.conjugate()
    errors = coefficients-fourier.pad(G, degree)
    L2, Linf = np.empty((len(P), 3), dtype=object), np.empty((len(P), 3), dtype=object)
    for k in range(len(P)):
        magnitudes = [norm(errors[k, degree+n]) for n in range(degree+1)]
        for j in range(3):
            finite_sup = sum(((1 if n == 0 else 2)*n**j*value
                              for n, value in enumerate(magnitudes)), arb(0))
            finite_square = sum(((1 if n == 0 else 2)*n**(2*j)*value**2
                                 for n, value in enumerate(magnitudes)), arb(0))
            Linf[k, j] = upper(finite_sup+2*strip_bound[k]*_geometric_tail(
                degree, j, (-width).exp()))
            L2[k, j] = upper((2*arb.pi()*(finite_square
                + 2*strip_bound[k]**2*_geometric_tail(degree, 2*j,
                                                    (-2*width).exp()))).sqrt())
    return {"G": G, "coefficients": coefficients,
            "derivative_L2": L2, "derivative_Linf": Linf,
            "strip_width": width, "strip_bound": strip_bound,
            "strip_margins": strip_margins, "alias_errors": alias_errors}


def basis_errors(frame, circle, frequency):
    """L2 derivative errors for Gamma times one normalized real basis vector."""
    errors = frame["derivative_L2"][circle]
    factor = 1/(arb.pi()*(2 if frequency == 0 else 1)).sqrt()
    return np.asarray([upper(factor*sum((comb(j, l)*frequency**l*errors[j-l]
                                       for l in range(j+1)), arb(0)))
                       for j in range(3)], dtype=object)
