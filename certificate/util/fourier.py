"""Finite Fourier algebra on circles with measure dtheta.

Arrays have shape (circle, 2*N+1, ...), with signed complex modes -N,...,N.
They enclose real-valued polynomials: negative coefficients are conjugates of
positive coefficients. Products are full bilinear convolutions, with no
conjugation or truncation. Sobolev norms use 2*pi*(1+n*n)**s.
"""

import numpy as np
from flint import acb, acb_poly, arb

from .arithmetic import norm, upper


def degree(f):
    assert f.ndim >= 2 and f.shape[1] > 0 and f.shape[1] % 2 == 1
    return (f.shape[1] - 1) // 2


def from_real_coefficients(real):
    """Convert coefficients from the real orthonormal basis
    1/sqrt(2*pi), cos(n*theta)/sqrt(pi), sin(n*theta)/sqrt(pi),
    to the complex basis exp(i*n*theta)
    """
    real = np.asarray(real, dtype=object)
    N = degree(real)
    result = np.full(real.shape, acb(0), dtype=object)
    root_pi = arb.pi().sqrt()
    for k in range(len(real)):
        for component in np.ndindex(real.shape[2:]):
            result[(k, N, *component)] = acb(real[(k, 0, *component)] / (2*arb.pi()).sqrt())
            for n in range(1, N+1):
                value = acb(real[(k, 2*n-1, *component)],
                            -real[(k, 2*n, *component)]) / (2*root_pi)
                result[(k, N+n, *component)] = value
                result[(k, N-n, *component)] = value.conjugate()
    assert all(x.is_finite() for x in result.flat)
    return result


def pad(f, N):
    """Embed a polynomial in modes -N,...,N without changing it."""
    M = degree(f)
    assert N >= M
    result = np.full((len(f), 2*N+1, *f.shape[2:]), acb(0), dtype=object)
    result[:, N-M:N+M+1] = f
    return result


def truncate(f, N):
    """Retain modes -N,...,N; the caller accounts for the discarded tail."""
    M = degree(f)
    assert 0 <= N <= M
    return f[:, M-N:M+N+1].copy()


def add(*polynomials):
    """Pad polynomials to their maximum degree and add."""
    N = max(degree(f) for f in polynomials)
    return sum((pad(f, N) for f in polynomials))


def scalar_times(scalar, vector):
    """Multiply a scalar polynomial by each vector/matrix component."""
    assert scalar.ndim == 2 and vector.ndim >= 3
    shape = vector.shape[2:]
    result = np.empty((len(vector), 2*(degree(scalar)+degree(vector))+1,
                       *shape), dtype=object)
    for component in np.ndindex(shape):
        result[(slice(None), slice(None), *component)] = product(
            scalar, vector[(slice(None), slice(None), *component)])
    return result


def inner_product(left, right):
    """Signed real L2 pairing, using only common Fourier modes."""
    assert left.shape[0] == right.shape[0] and left.shape[2:] == right.shape[2:]
    N = min(degree(left), degree(right))
    a, b = truncate(left, N), truncate(right, N)
    # Constant basis elements can be Arb; promote them before conjugating.
    value = sum((acb(x).conjugate()*y for x, y in zip(a.flat, b.flat)), acb(0))
    assert value.imag.contains(0)
    return 2*arb.pi()*value.real


def differentiate(f, j=1):
    """Differentiate in theta: mode n is multiplied by (i*n)**j."""
    assert j >= 0
    N = degree(f)
    result = f.copy()
    if j:
        for n in range(-N, N+1):
            result[:, N+n] = f[:, N+n] * acb(0, n)**j
    return result


def Lambda_dec(f):
    """Apply the model DtN operator: mode n is multiplied by |n|."""
    N = degree(f)
    result = f.copy()
    for n in range(-N, N+1):
        result[:, N+n] = f[:, N+n] * abs(n)
    return result


def product(left, right):
    """Full convolution of scalar polynomials; no coefficient conjugation."""
    assert left.ndim == right.ndim == 2 and len(left) == len(right)
    N = degree(left) + degree(right)
    result = np.full((len(left), 2*N+1), acb(0), dtype=object)
    for k in range(len(left)):
        values = (acb_poly(left[k].tolist()) * acb_poly(right[k].tolist())).coeffs()
        result[k, :len(values)] = values
    return result


def dot(left, right):
    """Pointwise vector dot product, using full bilinear convolution."""
    assert left.ndim == right.ndim == 3 and left.shape[2] == right.shape[2] > 0
    result = product(left[:, :, 0], right[:, :, 0])
    for j in range(1, left.shape[2]):
        result += product(left[:, :, j], right[:, :, j])
    return result


def cross(left, right):
    """Pointwise three-vector cross product, retaining every output mode."""
    assert left.ndim == right.ndim == 3 and left.shape[2] == right.shape[2] == 3
    return np.stack([product(left[:, :, 1], right[:, :, 2]) - product(left[:, :, 2], right[:, :, 1]),
                     product(left[:, :, 2], right[:, :, 0]) - product(left[:, :, 0], right[:, :, 2]),
                     product(left[:, :, 0], right[:, :, 1]) - product(left[:, :, 1], right[:, :, 0])], axis=2)


def integrate(f):
    """Return signed real integrals on each circle, including trailing axes."""
    constant = f[:, degree(f)]
    result = np.empty(constant.shape, dtype=object)
    for index in np.ndindex(result.shape):
        value = constant[index]
        assert value.is_finite() and value.imag.contains(0)
        result[index] = 2*arb.pi()*value.real
    return result


def Hs_norm(f, s=0):
    """Global Sobolev norm ceiling, with Euclidean/Frobenius component norm."""
    assert s >= 0
    N = degree(f)
    squares = arb(0)
    for row in f:
        for n, value in zip(range(-N, N+1), row):
            squares += (1+n*n)**s * norm(value)**2
    return upper((2*arb.pi()*squares).sqrt())


def coefficient_l1(f):
    """Per-circle sup-norm ceilings from sums of coefficient magnitudes."""
    degree(f)
    return np.asarray([upper(sum((norm(value) for value in row), arb(0)))
                       for row in f], dtype=object)


def circle_lower_bounds(f):
    """Lower bounds for a real polynomial from its mean and nonconstant modes."""
    constant = degree(f)
    tail = f.copy()
    tail[:, constant] = acb(0)
    return np.array([value.real.lower() for value in f[:, constant]]) - coefficient_l1(tail)


def evaluate(f, theta):
    """Enclose real values on an Arb theta interval, returning shape (b, ...).

    The method uses f_0 + 2Re(sum_{n>0} f_n exp(in*theta)) for evaluation; 
    because of this, inputs are assumed as enclosing conjugate-symmetric 
    coefficients of a real-valued polynomial, though this is not verified here.
    """
    assert theta.is_finite()
    N = degree(f)
    result = np.empty((len(f), *f.shape[2:]), dtype=object)
    for index in np.ndindex(result.shape):
        result[index] = f[(index[0], N, *index[1:])].real
    phase = acb(theta.cos(), theta.sin())
    power = acb(1)
    for n in range(1, N+1):
        power *= phase
        for index in np.ndindex(result.shape):
            result[index] += 2*(f[(index[0], N+n, *index[1:])]*power).real
    assert all(value.is_finite() for value in result.flat)
    return result
