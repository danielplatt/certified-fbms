"""Uniform configuration-velocity bounds in the prescribed circle chart."""

import numpy as np
from flint import arb

from .arithmetic import norm, upper


class _Jet:
    """A scalar interval with its first two derivatives in (a, b, s).

    The Hessian stores ordinary derivatives, without Taylor factorials.
    Only the product and scalar chain rules are needed for the circle chart.
    """

    def __init__(self, value, gradient=None, hessian=None):
        self.value = arb(value)
        self.gradient = (np.full(3, arb(0), dtype=object)
                         if gradient is None else gradient)
        self.hessian = (np.full((3, 3), arb(0), dtype=object)
                        if hessian is None else hessian)

    @classmethod
    def variable(cls, value, direction):
        result = cls(value)
        result.gradient[direction] = arb(1)
        return result

    def __add__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet(other)
        return _Jet(self.value + other.value,
                    self.gradient + other.gradient,
                    self.hessian + other.hessian)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.value, -self.gradient, -self.hessian)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet(other)
        return _Jet(
            self.value * other.value,
            self.gradient * other.value + self.value * other.gradient,
            self.hessian * other.value + self.value * other.hessian
            + np.outer(self.gradient, other.gradient)
            + np.outer(other.gradient, self.gradient))

    __rmul__ = __mul__

    def _compose(self, value, first, second):
        return _Jet(value, first * self.gradient,
                    first * self.hessian
                    + second * np.outer(self.gradient, self.gradient))

    def reciprocal(self):
        value = 1 / self.value
        return self._compose(value, -value * value, 2 * value * value * value)

    def __truediv__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet(other)
        return self * other.reciprocal()

    def __rtruediv__(self, other):
        return other * self.reciprocal()

    def sqrt(self):
        value = self.value.sqrt()
        return self._compose(value, 1 / (2 * value),
                             -1 / (4 * self.value * value))

    def exp(self):
        value = self.value.exp()
        return self._compose(value, value, value)


def _scaled_velocity_coefficients(radius, coordinates):
    """Jets of alpha_tilde, beta_tilde, in the real basis (1, cos, sin).

    Rows are the three coordinate velocities. If u=sqrt(1+a²+b²), the
    moving-frame components of p_a,p_b form
        M = I/u - (a,b)(a,b)^T / (u²(u+1)).
    Parallel transport of the frame along the shortest spherical geodesic
    gives the frame-spin one-form (b da-a db)/(u(u+1)). The radius coordinate
    satisfies tan(r(s)/2)=exp(s)tan(r(0)/2), so r_s/sin(r)=1.
    """
    a, b, s = [_Jet.variable(value, i)
               for i, value in enumerate(coordinates)]
    u = (1 + a*a + b*b).sqrt()
    denominator = u*u*(u + 1)
    M = [[1/u - a*a/denominator, -a*b/denominator],
         [-a*b/denominator, 1/u - b*b/denominator]]
    spin = [b/(u*(u + 1)), -a/(u*(u + 1))]
    t = s.exp() * (radius/2).tan()
    csc = (t + 1/t)/2
    cot = (1/t - t)/2

    alpha_tilde = np.asarray([[_Jet(0) for _ in range(3)] for _ in range(3)],
                             dtype=object)
    beta_tilde = np.asarray([[_Jet(0) for _ in range(3)] for _ in range(3)],
                            dtype=object)
    for i in range(2):
        alpha_tilde[i, 1], alpha_tilde[i, 2] = -csc*M[0][i], -csc*M[1][i]
        beta_tilde[i, 0] = spin[i]
        beta_tilde[i, 1], beta_tilde[i, 2] = cot*M[1][i], -cot*M[0][i]
    alpha_tilde[2, 0] = _Jet(-1)
    return alpha_tilde, beta_tilde


def _derivative_tensors(coefficients, directions):
    """Select the active velocity and differentiation coordinates."""
    values = np.asarray([[coefficients[i, n].value for n in range(3)]
                         for i in directions], dtype=object)
    first = np.asarray([[[coefficients[i, n].gradient[j] for n in range(3)]
                         for j in directions] for i in directions],
                       dtype=object)
    second = np.asarray([
        [[[coefficients[i, n].hessian[j, k] for n in range(3)]
          for k in directions] for j in directions] for i in directions],
        dtype=object)
    return values, first, second


def configuration_bounds(c0, free_coordinates, r_star):
    """prop:configuration-bounds: a common C_c on the parameter ball.

    Each circle uses a three-dimensional interval box containing its part of
    |mu|<=r_star. Fixed coordinates stay zero. For derivative orders 0, 1, 2,
    sum the Frobenius norms of the real (1,cos,sin) coefficient tensors.
    Cauchy--Schwarz bounds their contractions with unit parameter directions;
    the triangle inequality bounds the supremum over theta. Taking a maximum
    over circles also bounds the supremum over Xi, without a factor of b.

    The maxima for alpha_tilde and beta_tilde are taken separately before
    addition, since their largest values may occur on different circles.
    The maximum over derivative orders gives the uniform bounds and, by the
    mean-value formula on the parameter ball, both Lipschitz bounds in the
    proposition.

    Returned tensor bounds have axes (derivative order, circle). They are
    upper endpoints, as is C_c; the two derivative orders include only the
    selected coordinates, in the supplied ordering.
    """
    r_star = arb(r_star)
    assert r_star >= 0
    b = len(c0["r"])
    alpha_tilde_bounds = np.full((3, b), arb(0), dtype=object)
    beta_tilde_bounds = np.full((3, b), arb(0), dtype=object)
    for k, radius in enumerate(c0["r"]):
        directions = [raw % 3 for raw in free_coordinates if raw // 3 == k]
        if not directions:
            continue
        coordinates = [arb(0, r_star) if i in directions else arb(0)
                       for i in range(3)]
        alpha_tilde, beta_tilde = _scaled_velocity_coefficients(radius, coordinates)
        for coefficients, bounds in ((alpha_tilde, alpha_tilde_bounds),
                                     (beta_tilde, beta_tilde_bounds)):
            for order, tensor in enumerate(_derivative_tensors(coefficients,
                                                               directions)):
                bounds[order, k] = upper(sum(
                    (norm(tensor[..., n]) for n in range(3)), arb(0)))
    by_order = np.asarray([
        upper(max(alpha_tilde_bounds[order]) + max(beta_tilde_bounds[order]))
        for order in range(3)], dtype=object)
    return {"C_c": max(by_order), "C_c_by_order": by_order,
            "alpha_tilde_tensor_bounds": alpha_tilde_bounds,
            "beta_tilde_tensor_bounds": beta_tilde_bounds}
