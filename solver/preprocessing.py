"""Prepare circular boundary data for a free-boundary minimal surface in the unit ball.

First minimize the Thomson energy of points on the unit sphere. Use these points
as centres of both the holes in a spherical parameter domain and the initial
boundary circles on the sphere bounding the ball. Then predict their angular radii:
alpha for the domain holes and beta for the image circles. Each circle has its
own alpha and beta; all radii are measured in radians.
"""

from itertools import combinations
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, minimize


def fibonacci_points(count, *, seed, perturbation):
    """Generate a reproducibly perturbed Fibonacci configuration on the sphere."""
    k = np.arange(count) + .5
    z = 1 - 2 * k / count
    angle = np.pi * (3 - np.sqrt(5)) * k
    points = np.column_stack((np.sqrt(1-z*z) * np.cos(angle),
                              np.sqrt(1-z*z) * np.sin(angle), z))
    points += perturbation * np.random.default_rng(seed).normal(size=points.shape)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def arrange_points(points, *, optimizer_options):
    """Minimize sum_{i<j} 1/|points[i] - points[j]| with each point on the unit sphere."""
    first, second = np.array(list(combinations(range(len(points)), 2))).T
    angles = np.column_stack((np.arccos(points[:, 2]),
                             np.arctan2(points[:, 1], points[:, 0])))

    def energy(vector):
        theta, phi = vector.reshape(-1, 2).T
        positions = jnp.column_stack((jnp.sin(theta) * jnp.cos(phi),
                                      jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)))
        return jnp.sum(1 / jnp.linalg.norm(positions[first] - positions[second], axis=1))

    result = minimize(jax.jit(jax.value_and_grad(energy)), angles.ravel(),
                      jac=True, hess=jax.jit(jax.hessian(energy)),
                      method="trust-exact", options=optimizer_options)
    theta, phi = result.x.reshape(-1, 2).T
    return np.column_stack((np.sin(theta) * np.cos(phi),
                            np.sin(theta) * np.sin(phi), np.cos(theta)))


def compute_radii(points, *, exponent, power, root_options):
    """Predict domain and image circle radii from the supplied unit centres.

    This uses heuristic formulae obtained from fitting known solutions with small
    numbers of boundary components. For b boundary components, the sum of all
    boundary lengths is guessed as
        L = 2*pi*b*s,
    where s solves an equation given by all pairwise point distances.

    The i-th boundary length length_i is then guessed as
        U_i = sum_{j != i} |p_i-p_j|**(-exponent),
        w_i = U_i**power,    length_i = L*w_i/sum_j w_j,
    with exponent=1.25 and power=-7.274367662056633.
    """
    b = len(points)
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distance, 1)  # Omit self-interactions in the logarithmic sum.
    constant = (np.log((b - 1) / 2)
                - np.sum((points @ points.T) * np.log(distance)) / b
                + (b - 2 + np.sum(points.sum(axis=0) ** 2) / b) / (2 * (b - 1)))
    sine = brentq(lambda s: s * (constant + np.arctanh(s)) - 1,
                  0, np.nextafter(1.0, 0.0), **root_options)
    total_length = 2 * np.pi * b * sine

    np.fill_diagonal(distance, np.inf)  # Omit self-interactions in the Riesz sum.
    potential = np.sum(distance ** (-exponent), axis=1)
    weights = potential ** power
    lengths = total_length * weights / weights.sum()
    beta = np.arcsin(lengths / (2 * np.pi))
    uniform_alpha = 2 * np.arctan(np.sqrt((1 - sine) / (1 + sine)) / (b - 1))
    alpha = uniform_alpha * beta / np.arcsin(sine)

    e1 = np.eye(3)[np.argmin(np.abs(points), axis=1)]
    e1 -= np.sum(e1 * points, axis=1, keepdims=True) * points
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    frames = np.stack((e1, np.cross(points, e1)), axis=1)
    return alpha, beta, frames
