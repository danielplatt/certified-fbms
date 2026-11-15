"""Uniform configuration-velocity bounds in the prescribed circle chart."""

import numpy as np
from flint import arb

from .arithmetic import norm, upper


class _Jet:
    """Interval enclosures of a scalar function's value, gradient and Hessian.

    Derivatives use the local coordinates (a1, a2, s) of one cap. The
    coordinates a1 and a2 move its centre in the reference tangent directions;
    s is the change in log(tan(r/2)) from the reference radius.

    value is an Arb enclosure of the function's value. gradient and hessian
    are NumPy arrays of Arb enclosures with shapes (3,) and (3, 3), holding
    first and second partial derivatives over the same coordinate box.
    Both derivative axes follow (a1, a2, s). The Hessian includes mixed
    derivatives and stores ordinary derivatives, without Taylor factorials.

    See eqn:configuration-local-coordinates.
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
    """Jets of the coefficients of alpha_tilde and beta_tilde in the real
    basis (1, cos(theta), sin(theta)).

    For one cap and a configuration velocity, the normalised velocities are
        alpha_tilde(theta) = (-r_dot - <p_dot,e1>*cos(theta)
                              - <p_dot,e2>*sin(theta)) / sin(r),
        beta_tilde(theta) = cos(r)/sin(r) * (<p_dot,e2>*cos(theta)
                             - <p_dot,e1>*sin(theta)) + <e1_dot,e2>.
    Here r and e1,e2 belong to the current cap and transported frame; dots
    denote derivatives along the configuration variation. The argument
    radius is the reference radius r(0).

    Rows correspond to unit variations of a1, a2, s, respectively.
    If u=sqrt(1+a1²+a2²), the moving-frame components of p_a1,p_a2 form
        M = I/u - (a1,a2)(a1,a2)^T / (u²(u+1)).
    Parallel transport of the frame along the shortest spherical geodesic
    gives the frame-spin one-form (a2 da1-a1 da2)/(u(u+1)). The radius
    coordinate satisfies tan(r(s)/2)=exp(s)tan(r(0)/2), so r_s/sin(r)=1.

    For the velocity formulas, see eqn:normal-velocity-fourier and
    eqn:tangential-velocity-fourier, with the normalisation in
    lem:DtN-derivative. For the chart, see eqn:configuration-local-coordinates.
    """
    a1, a2, s = [_Jet.variable(value, i)
                 for i, value in enumerate(coordinates)]
    u = (1 + a1*a1 + a2*a2).sqrt()
    denominator = u*u*(u + 1)
    M = [[1/u - a1*a1/denominator, -a1*a2/denominator],
         [-a1*a2/denominator, 1/u - a2*a2/denominator]]
    spin = [a2/(u*(u + 1)), -a1/(u*(u + 1))]
    # t = tan(r(s)/2); the half-angle identities give sin(r(s)), cos(r(s)).
    t = s.exp() * (radius/2).tan()
    sin_r = 2*t/(1 + t*t)
    cos_r = (1 - t*t)/(1 + t*t)

    alpha_tilde = np.asarray([[_Jet(0) for _ in range(3)] for _ in range(3)],
                             dtype=object)
    beta_tilde = np.asarray([[_Jet(0) for _ in range(3)] for _ in range(3)],
                            dtype=object)
    for i in range(2):
        alpha_tilde[i, 1] = -M[0][i] / sin_r
        alpha_tilde[i, 2] = -M[1][i] / sin_r
        beta_tilde[i, 0] = spin[i]
        beta_tilde[i, 1] = cos_r*M[1][i] / sin_r
        beta_tilde[i, 2] = -cos_r*M[0][i] / sin_r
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
    """Bound normalised boundary velocities and their configuration derivatives.

    In manuscript notation, alpha_tilde(mu, h) and beta_tilde(mu, h) are the
    velocities at configuration mu in direction h. Derivatives below are
    with respect to mu, holding h fixed. All bounds are uniform for
    |mu| <= r_star, with fixed coordinates zero.

    Args:
        c0: Reference configuration dictionary; r contains the b angular
            radii as Arb entries, shape (b,).
        free_coordinates: Ordered sequence of free raw-coordinate indices.
            For zero-based cap k, indices 3*k, 3*k+1, 3*k+2 select a1, a2, s.
        r_star: Non-negative scalar convertible to Arb; the Euclidean
            configuration-parameter radius.

    Returns:
        A dictionary of Arb upper endpoints:
        C_c: Common bound for the velocities, their first configuration
            derivatives, and their respective Lipschitz constants, with
            unit velocity and differentiation directions.
        C_c_by_order: NumPy array of shape (3,), for configuration derivative
            orders 0, 1, 2. Each entry is the largest alpha_tilde bound plus
            the largest beta_tilde bound over all circles.
        alpha_tilde_tensor_bounds, beta_tilde_tensor_bounds: NumPy arrays
            of shape (3, b), with axes (configuration derivative order,
            circle). Each entry bounds the Linfinity norm after contraction
            against unit free-coordinate directions, using the sum of the
            Frobenius norms of the three Fourier coefficient tensors.
            Circles with no free coordinates have zero entries.

    See lem:configuration-bounds.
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
