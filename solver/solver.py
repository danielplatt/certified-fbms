"""Fourier solution of the boundary and conformal-moduli criticality equations."""

import jax
import jax.numpy as jnp
import equinox as eqx
from jax.flatten_util import ravel_pytree
import lineax as lx
import numpy as np
import optimistix as optx
from scipy.linalg import qr

from util.DtN import dtn, fourier_basis


class BatchedLU(lx.LU):
    """Build the Jacobian a few columns at a time, then use ordinary library LU.

    JAX computes the derivatives automatically. Limiting the number of columns
    computed together avoids large temporary arrays when differentiating the
    DtN map. The blocks separate curve coefficients, domain parameters and
    rotation multipliers, so JAX can skip irrelevant geometry derivatives.
    """

    batch_size: int
    block_sizes: tuple[int, ...]

    def init(self, operator, options):
        blocks, start = [], 0
        for size in self.block_sizes:
            # Constant zero blocks let JAX omit unneeded geometry derivatives.
            column = lambda x: operator.mv(
                jnp.pad(x, (start, operator.in_size() - start - size)))
            blocks.append(jax.lax.map(column, jnp.eye(size), batch_size=self.batch_size))
            start += size
        return super().init(lx.MatrixLinearOperator(jnp.concatenate(blocks).T), options)


def circle_chart(displacement, point, alpha, frame, theta):
    """Move a circle, transporting its frame by the shortest spherical rotation."""
    tangent = displacement[:2] @ frame
    moved_point = (point + tangent) / jnp.sqrt(1 + tangent @ tangent)
    axis = jnp.cross(point, moved_point)
    first = jnp.cross(axis, frame)
    moved_frame = frame + first + jnp.cross(axis, first) / (1 + point @ moved_point)
    moved_alpha = 2 * jnp.arctan(jnp.tan(alpha / 2) * jnp.exp(displacement[2]))
    radial = (jnp.cos(theta)[:, None] * moved_frame[0]
              + jnp.sin(theta)[:, None] * moved_frame[1])
    boundary = jnp.cos(moved_alpha) * moved_point + jnp.sin(moved_alpha) * radial
    return boundary, (moved_point, moved_alpha, moved_frame)


def _moduli_gradient(curve, flux, velocity, points, alpha, frames, theta):
    """Hadamard variation, including the tangential motion of the circle chart."""
    frequencies = jnp.fft.fftfreq(len(theta), 1 / len(theta))
    derivative = jnp.fft.ifft(1j * frequencies[None, :, None]
                            * jnp.fft.fft(curve, axis=1), axis=1).real
    radial = (jnp.cos(theta)[None, :, None] * frames[:, None, 0]
              + jnp.sin(theta)[None, :, None] * frames[:, None, 1])
    normal = (jnp.sin(alpha)[:, None, None] * points[:, None]
              - jnp.cos(alpha)[:, None, None] * radial)
    angular = (-jnp.sin(theta)[None, :, None] * frames[:, None, 0]
               + jnp.cos(theta)[None, :, None] * frames[:, None, 1])
    normal_velocity = jnp.einsum("bncj,bnc->bnj", velocity, normal) / jnp.sin(alpha)[:, None, None]
    tangent_velocity = jnp.einsum("bncj,bnc->bnj", velocity, angular) / jnp.sin(alpha)[:, None, None]
    stress = jnp.sum(derivative ** 2 - flux ** 2, axis=-1) / 2
    product = jnp.sum(derivative * flux, axis=-1)
    return (2 * jnp.pi / len(theta)) * jnp.sum(
        normal_velocity * stress[..., None] - tangent_velocity * product[..., None], axis=1)


def residual(parameters, context):
    """Gradient in a tangent Fourier chart, with domain and rotation gauge fixing."""
    *geometry, scales = context
    parameters = jax.tree.map(jnp.multiply, parameters, scales)
    tangent_coefficients, moduli, multipliers = parameters
    points, alpha, frames, gamma, tangent_frame, basis, theta, free, rotations, dtn_degree = geometry
    tangent = jnp.einsum("nm,bma->bna", basis, tangent_coefficients)
    length = jnp.sqrt(1 + jnp.sum(tangent ** 2, axis=-1, keepdims=True))
    curve = (gamma + jnp.einsum("bnca,bna->bnc", tangent_frame, tangent)) / length

    displacement = jnp.zeros(3 * len(points)).at[free].set(moduli).reshape(-1, 3)
    velocity, (points, alpha, frames) = jax.vmap(
        jax.jacfwd(circle_chart, has_aux=True), in_axes=(0, 0, 0, 0, None)
    )(displacement, points, alpha, frames, theta)
    flux = dtn(points, alpha, frames, curve, degree=dtn_degree)
    projected = flux - curve * jnp.sum(curve * flux, axis=-1, keepdims=True)
    boundary_gradient = jnp.einsum("bnca,bnc->bna", tangent_frame, projected) / length
    weight = 2 * jnp.pi / len(theta)
    boundary_gradient = weight * jnp.einsum("nm,bna->bma", basis, boundary_gradient)
    boundary_gradient += jnp.einsum("bmaj,j->bma", rotations, multipliers)

    domain_gradient = _moduli_gradient(curve, flux, velocity, points, alpha, frames, theta)
    rotation_constraints = jnp.einsum("bma,bmaj->j", tangent_coefficients, rotations)
    return jax.tree.map(jnp.multiply, scales,
                        (boundary_gradient, domain_gradient.ravel()[free], rotation_constraints))


def _boundary_chart(coefficients, storage_basis, basis, theta):
    """Normalize the Fourier trace and form its tangent frame and rotation border."""
    polynomial = jnp.einsum("nm,bmc->bnc", storage_basis, coefficients)
    gamma = polynomial / jnp.linalg.norm(polynomial, axis=-1, keepdims=True)
    frequencies = jnp.fft.fftfreq(len(theta), 1 / len(theta))
    derivative = jnp.fft.ifft(1j * frequencies[None, :, None]
                            * jnp.fft.fft(gamma, axis=1), axis=1).real
    tangent = derivative / jnp.linalg.norm(derivative, axis=-1, keepdims=True)
    tangent_frame = jnp.stack((jnp.cross(gamma, tangent), tangent), axis=-1)
    rotation_fields = jnp.cross(jnp.eye(3)[None, None], gamma[:, :, None])
    weight = 2 * jnp.pi / len(theta)
    gram = weight * jnp.einsum("bnjc,bnkc->jk", rotation_fields, rotation_fields)
    rotation_fields = jnp.einsum("bnjc,jk->bnck", rotation_fields,
                                jnp.linalg.inv(jnp.linalg.cholesky(gram).T))
    rotations = weight * jnp.einsum("nm,bnca,bncj->bmaj", basis, tangent_frame, rotation_fields)
    return gamma, tangent_frame, rotations


@eqx.filter_jit
def newton_step(state, basis, storage_basis, theta, free, scales, dtn_degree, step_size, newton):
    """Apply one library Newton correction in the current boundary/domain chart."""
    points, alpha, frames, coefficients = state
    gamma, tangent_frame, rotations = _boundary_chart(coefficients, storage_basis, basis, theta)
    context = (points, alpha, frames, gamma, tangent_frame, basis, theta, free, rotations, dtn_degree, scales)
    zero = (jnp.zeros((len(points), basis.shape[1], 2)), jnp.zeros(len(free)), jnp.zeros(3))
    zero, unravel = ravel_pytree(zero)
    equations = lambda x, args: ravel_pytree(residual(unravel(x), args))[0]
    correction = unravel(optx.root_find(equations, newton, zero, args=context,
                                        max_steps=1, throw=False).value)
    correction = jax.tree.map(jnp.multiply, correction, scales)
    tangent = jnp.einsum("nm,bma->bna", basis, step_size * correction[0])
    gamma = gamma + jnp.einsum("bnca,bna->bnc", tangent_frame, tangent)
    gamma /= jnp.sqrt(1 + jnp.sum(tangent ** 2, axis=-1, keepdims=True))
    coefficients = (2 * jnp.pi / len(theta)) * jnp.einsum("nm,bnc->bmc", storage_basis, gamma)
    displacement = jnp.zeros(3 * len(points)).at[free].set(step_size * correction[1]).reshape(-1, 3)
    _, (points, alpha, frames) = jax.vmap(circle_chart, in_axes=(0, 0, 0, 0, None))(
        displacement, points, alpha, frames, theta)
    return points, alpha, frames, coefficients


def solve(points, alpha, beta, frames, *, degree, polynomial_degree, dtn_degree,
          samples, step_sizes, frozen_moduli, newton):
    """Execute fixed Newton steps from round curves.

    Args:
        points: Unit centres of the b domain holes and initial image circles,
            shape (b, 3).
        alpha: Initial angular radii of the domain holes, shape (b,), in radians.
        beta: Initial angular radii of the image circles, shape (b,), in radians.
        frames: Orthonormal tangent frames at ``points``, shape (b, 2, 3),
            with the two frame vectors stored as rows.
        degree: Fourier degree of the R^2-valued correction (in a local tangent basis
            along the boundary curve) being solved for in each Newton step.
        polynomial_degree: Fourier degree of the R^3-valued maps that (after normalisation)
            parametrise the boundary curves.
        dtn_degree: Fourier degree up to which the Dirichlet-to-Neumann correction to
            the model operator |D| is computed.
        samples: Number of uniformly spaced angular samples per circle used for the
            pseudospectral method.
        step_sizes: Sequence of damping factors, one per Newton step.
        frozen_moduli: Flat indices of domain increments held at zero. Each
            circle contributes two centre displacements along its frame, followed
            by the change in log(tan(alpha/2)).
        newton: Configured ``optimistix.Newton`` instance, including its linear solver.

    Returns:
        A dictionary of JAX arrays: ``points``, ``alpha`` and ``frames`` give the
        final domain geometry, with the same shapes as the inputs;
        ``coefficients`` has shape (b, 2*polynomial_degree + 1, 3) and gives a
        polynomial P in the orthonormal real basis returned by ``fourier_basis``
        (constant, cosine, sine, ...). The image boundary trace is P/|P|.
    """
    points, alpha, beta, frames = map(jnp.asarray, (points, alpha, beta, frames))
    theta = 2 * jnp.pi * jnp.arange(samples) / samples
    basis = fourier_basis(theta, degree)
    storage_basis = fourier_basis(theta, polynomial_degree)
    coefficients = jnp.zeros((len(points), 2 * polynomial_degree + 1, 3))
    coefficients = coefficients.at[:, 0].set(jnp.sqrt(2 * jnp.pi) * jnp.cos(beta)[:, None] * points)
    coefficients = coefficients.at[:, 1:3].set(jnp.sqrt(jnp.pi) * jnp.sin(beta)[:, None, None] * frames)
    free = jnp.asarray(np.delete(np.arange(3 * len(points)), frozen_moduli))
    # Symmetric scaling balances angular derivatives and the small log-radius block.
    modes = jnp.concatenate((jnp.ones(1), jnp.repeat(jnp.arange(1, degree + 1), 2)))
    boundary_scale = jnp.broadcast_to(1 / jnp.sqrt(modes)[None, :, None],
                                      (len(points), 2 * degree + 1, 2))
    domain_scale = jnp.ones((len(points), 3)).at[:, 2].set(1 / jnp.sin(beta))
    scales = boundary_scale, domain_scale.ravel()[free], jnp.ones(3)
    state = points, alpha, frames, coefficients
    for step_size in step_sizes:
        state = newton_step(state, basis, storage_basis, theta, free, scales,
                            dtn_degree, step_size, newton)
    points, alpha, frames, coefficients = state
    return dict(points=points, alpha=alpha, frames=frames, coefficients=coefficients)


def newton_context(state, beta, *, degree, storage, dtn_degree, samples):
    """Fix six conformal-domain freedoms and use the production Newton step."""
    points, alpha, frames, coefficients = map(np.asarray, state)
    storage = max(storage, coefficients.shape[1] // 2)
    rotations = np.cross(np.eye(3)[None], points[:, None])
    gauge = np.zeros((len(points), 3, 6))
    gauge[:, :2, :3] = np.einsum("bac,bjc->baj", frames, rotations)
    gauge[:, :2, 3:] = np.cos(alpha)[:, None, None] * frames
    gauge[:, 2, 3:] = -points
    frozen = qr(gauge.reshape(-1, 6).T, pivoting=True, mode="economic")[2][:6]
    free = jnp.asarray(np.delete(np.arange(3 * len(points)), frozen))
    coefficients = np.pad(coefficients, ((0, 0), (0, 2 * storage + 1 - coefficients.shape[1]), (0, 0)))
    state = tuple(map(jnp.asarray, (points, alpha, frames, coefficients)))
    theta = 2 * jnp.pi * jnp.arange(samples) / samples
    basis, stored = fourier_basis(theta, degree), fourier_basis(theta, storage)
    modes = jnp.concatenate((jnp.ones(1), jnp.repeat(jnp.arange(1, degree + 1), 2)))
    boundary_scale = jnp.broadcast_to(1 / jnp.sqrt(modes)[None, :, None], (len(points), 2 * degree + 1, 2))
    domain_scale = jnp.ones((len(points), 3)).at[:, 2].set(1 / jnp.sin(beta))
    scales = boundary_scale, domain_scale.ravel()[free], jnp.ones(3)
    linear_solver = BatchedLU(batch_size=8, block_sizes=(2 * len(points) * (2 * degree + 1), len(free), 3))
    newton = optx.Newton(rtol=1e-14, atol=1e-14, linear_solver=linear_solver)
    return state, (basis, stored, theta, free, scales, dtn_degree), newton


@eqx.filter_jit
def residual_norm(state, context):
    """Norm of the finite Fourier equations, including domain variations."""
    points, alpha, frames, coefficients = state
    basis, stored, theta, free, scales, dtn_degree = context
    gamma, tangent_frame, rotations = _boundary_chart(coefficients, stored, basis, theta)
    args = (points, alpha, frames, gamma, tangent_frame, basis, theta, free, rotations, dtn_degree, scales)
    zero = jnp.zeros((len(points), basis.shape[1], 2)), jnp.zeros(len(free)), jnp.zeros(3)
    values = residual(zero, args)
    return jnp.sqrt(sum(jnp.sum(value ** 2) for value in values))



def solve_stages(points, alpha, beta, frames, *, stages):
    """Solve from round curves using fixed Fourier continuation stages."""
    points, alpha, beta, frames = map(jnp.asarray, (points, alpha, beta, frames))
    coefficients = jnp.zeros((len(points), 2 * stages[0][1] + 1, 3))
    coefficients = coefficients.at[:, 0].set(jnp.sqrt(2 * jnp.pi) * jnp.cos(beta)[:, None] * points)
    coefficients = coefficients.at[:, 1:3].set(jnp.sqrt(jnp.pi) * jnp.sin(beta)[:, None, None] * frames)
    state = points, alpha, frames, coefficients
    for degree, storage, dtn_degree, samples, step_sizes in stages:
        state, context, newton = newton_context(
            state, beta, degree=degree, storage=storage, dtn_degree=dtn_degree, samples=samples)
        for iteration, step_size in enumerate(step_sizes):
            state = newton_step(state, *context, jnp.asarray(step_size), newton)
            print("degree", degree, "iteration", iteration,
                  "finite_norm", float(residual_norm(state, context)), flush=True)
    return state
