"""Mixed-precision Newton refinement of Fourier boundary data.

Arb evaluates residuals and state updates. JAX supplies float64 Jacobians,
factored once per stage by SciPy. The caller sets ``flint.ctx.prec``.
These are numerical approximations, not interval existence certificates.
"""

import json
from math import ceil, log10
from pathlib import Path
import time

import equinox as eqx
from flint import acb, arb, ctx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from solver import _boundary_chart, newton_context, residual
from util.DtN import dtn, fourier_basis, matmul


def normalize(vectors):
    """Normalize the last axis in Arb arithmetic."""
    norms = np.array([sum(row * row).sqrt() for row in vectors.reshape(-1, 3)],
                     dtype=object).reshape(vectors.shape[:-1])
    return vectors / norms[..., None]


def boundary_chart(coefficients, basis):
    """Evaluate the normalized Fourier trace and its two tangent directions."""
    polynomial = np.array([matmul(basis, c) for c in coefficients], dtype=object)
    gamma = normalize(polynomial)
    samples = basis.shape[0]
    modes = list(range((samples + 1) // 2)) + list(range(-(samples // 2), 0))
    angular = np.empty(gamma.shape, dtype=object)
    for circle in range(len(gamma)):
        for coordinate in range(3):
            transformed = acb.dft(gamma[circle, :, coordinate])
            differentiated = acb.dft([z * acb(0, n) for z, n in zip(transformed, modes)],
                                     inverse=True)
            angular[circle, :, coordinate] = [z.real for z in differentiated]
    tangent = normalize(angular)
    return gamma, angular, np.stack((np.cross(gamma, tangent), tangent), axis=-1)


def high_precision_residual(state, context):
    """Evaluate the bordered equations at zero chart displacement."""
    points, alpha, frames, coefficients = state
    basis, storage_basis, theta, free, scales, degree = context
    gamma, angular, tangent_frame = boundary_chart(coefficients, storage_basis)
    flux = dtn(points, alpha, frames, gamma, degree=degree, arithmetic="arb")
    projected = flux - gamma * np.sum(gamma * flux, axis=-1, keepdims=True)
    gradient = np.sum(tangent_frame * projected[..., None], axis=2)
    weight = 2 * arb.pi() / len(theta)
    boundary = np.array([weight * matmul(basis.T, g) for g in gradient], dtype=object)

    # Hadamard derivatives of the same centre/log-radius chart as solver.py.
    stress = np.sum(angular * angular - flux * flux, axis=-1) / 2
    product = np.sum(angular * flux, axis=-1)
    sine = np.array([a.sin() for a in alpha], dtype=object)[:, None]
    cotangent = np.array([1 / a.tan() for a in alpha], dtype=object)[:, None]
    cosine_theta = np.array([t.cos() for t in theta], dtype=object)
    sine_theta = np.array([t.sin() for t in theta], dtype=object)
    domain = weight * np.stack((
        np.sum(-cosine_theta * stress / sine + cotangent * sine_theta * product, axis=1),
        np.sum(-sine_theta * stress / sine - cotangent * cosine_theta * product, axis=1),
        -np.sum(stress, axis=1)), axis=1)
    return np.concatenate(((boundary * scales[0]).ravel(),
                           domain.ravel()[free] * scales[1], [arb(0)] * 3))


@eqx.filter_jit
def jacobian(state, context):
    """Differentiate the float64 residual in small batches of columns."""
    points, alpha, frames, coefficients = state
    basis, storage_basis, theta, free, scales, degree = context
    gamma, tangent_frame, rotations = _boundary_chart(coefficients, storage_basis, basis, theta)
    args = (points, alpha, frames, gamma, tangent_frame, basis, theta, free, rotations, degree, scales)
    zeros = (jnp.zeros((len(points), basis.shape[1], 2)), jnp.zeros(len(free)), jnp.zeros(3))
    zero, unravel = ravel_pytree(zeros)
    equations = lambda x: ravel_pytree(residual(unravel(x), args))[0]
    blocks, start = [], 0
    for size in (zeros[0].size, len(free), 3):
        column = lambda x: jax.jvp(equations, (zero,),
            (jnp.pad(x, (start, len(zero) - start - size)),))[1]
        blocks.append(jax.lax.map(column, jnp.eye(size), batch_size=4))
        start += size
    return jnp.concatenate(blocks).T


def prepare_context(state, beta, *, degree, storage, dtn_degree, samples,
                    jacobian_dtn_degree=None):
    """Keep the production gauge/scaling and factor a float64 Jacobian."""
    data = tuple(jnp.asarray(np.asarray(x, dtype=float)) for x in state)
    numerical_degree = dtn_degree if jacobian_dtn_degree is None else jacobian_dtn_degree
    data, context, _ = newton_context(data, beta, degree=degree, storage=storage,
                                     dtn_degree=numerical_degree, samples=samples)
    points, alpha, frames, coefficients = state
    storage = data[3].shape[1] // 2
    padded = np.full((len(points), 2 * storage + 1, 3), arb(0), dtype=object)
    padded[:, :coefficients.shape[1]] = coefficients
    state = points, alpha, frames, padded
    theta = np.array([2 * arb.pi() * k / samples for k in range(samples)], dtype=object)
    scales = tuple(np.array([arb(float(v)) for v in np.asarray(x).ravel()],
                            dtype=object).reshape(x.shape) for x in context[4])
    high = (fourier_basis(theta, degree, arithmetic="arb"),
            fourier_basis(theta, storage, arithmetic="arb"), theta,
            np.asarray(context[3]), scales, dtn_degree)
    matrix = np.asarray(jacobian(data, context))
    return state, high, lu_factor(matrix)


def update_state(state, correction, context):
    """Apply a tangent correction, project its trace, and move the holes."""
    points, alpha, frames, coefficients = state
    basis, storage_basis, theta, free, scales, degree = context
    boundary_size = len(points) * basis.shape[1] * 2
    boundary = correction[:boundary_size].reshape(len(points), basis.shape[1], 2) * scales[0]
    displacement = np.full((len(points), 3), arb(0), dtype=object)
    displacement.ravel()[free] = correction[boundary_size:boundary_size + len(free)] * scales[1]
    gamma, _, tangent_frame = boundary_chart(coefficients, storage_basis)
    tangent = np.array([matmul(basis, c) for c in boundary], dtype=object)
    gamma = normalize(gamma + np.sum(tangent_frame * tangent[:, :, None, :], axis=-1))
    weight = 2 * arb.pi() / len(theta)
    coefficients = np.array([weight * matmul(storage_basis.T, g) for g in gamma], dtype=object)
    moved_points, moved_alpha, moved_frames = [], [], []
    for p, a, f, delta in zip(points, alpha, frames, displacement):
        moved = normalize((p + delta[:2] @ f)[None])[0]
        axis = np.cross(p, moved)
        first = np.cross(axis, f)
        transported = f + first + np.cross(axis, first) / (1 + p @ moved)
        moved_points.append(moved)
        moved_frames.append(transported)
        moved_alpha.append(2 * ((a / 2).tan() * delta[2].exp()).atan())
    return tuple(np.array([x.mid() for x in np.asarray(a).ravel()],
                          dtype=object).reshape(np.shape(a))
                 for a in (moved_points, moved_alpha, moved_frames, coefficients))


def correction_with_low_lu(residual, factor, circles, low_degree, degree):
    """Solve the low modes on each circle; use the scaled identity on added modes."""
    if not 0 <= low_degree <= degree:
        raise ValueError("The Jacobian degree must not exceed the correction degree.")
    boundary_size = 2 * circles * (2 * degree + 1)
    indices = np.arange(boundary_size).reshape(circles, 2 * degree + 1, 2)
    indices = np.concatenate((indices[:, :2 * low_degree + 1].ravel(),
                              np.arange(boundary_size, len(residual))))
    correction = -np.asarray(residual, dtype=float)
    correction[indices] = -lu_solve(factor, np.asarray(residual[indices], dtype=float))
    return np.array([arb(float(x)) for x in correction], dtype=object)


def _extended_context(state, low_context, *, degree, storage, dtn_degree, samples):
    points, alpha, frames, coefficients = state
    storage = max(storage, coefficients.shape[1] // 2)
    padded = np.full((len(points), 2 * storage + 1, 3), arb(0), dtype=object)
    padded[:, :coefficients.shape[1]] = coefficients
    theta = np.array([2 * arb.pi() * k / samples for k in range(samples)], dtype=object)
    frequencies = np.concatenate(([1], np.repeat(np.arange(1, degree + 1), 2)))
    scale = np.array([1 / arb(int(n)).sqrt() for n in frequencies], dtype=object)
    boundary_scale = np.broadcast_to(scale[None, :, None], (len(points), len(scale), 2))
    context = (fourier_basis(theta, degree, arithmetic="arb"),
               fourier_basis(theta, storage, arithmetic="arb"), theta,
               low_context[3], (boundary_scale, *low_context[4][1:]), dtn_degree)
    return (points, alpha, frames, padded), context


def refine(state, beta, *, stages, jacobian_degree=None,
           jacobian_dtn_degree=None, tolerance=None):
    """Run stages ``(degree, storage, dtn_degree, samples, iterations)``.

    By default each stage factors its own Jacobian. ``jacobian_degree`` reuses
    one initial low-mode factor and its fixed gauge throughout the stages;
    added modes use the scaled identity. ``jacobian_dtn_degree`` lowers only
    the Jacobian's DtN cutoff. A tolerance allows early stopping; only the
    final stage must attain it, otherwise refinement raises ``RuntimeError``.
    """
    low_context = context = factor = None
    converged = False
    threshold = None if tolerance is None else arb(tolerance)
    if threshold is not None and (not threshold.is_finite() or not threshold > 0):
        raise ValueError("The residual tolerance must be positive and finite.")
    for degree, storage, dtn_degree, samples, iterations in stages:
        started = time.monotonic()
        converged = False
        if jacobian_degree is not None and not 0 <= jacobian_degree <= degree:
            raise ValueError("The Jacobian degree must not exceed any correction degree.")
        if jacobian_degree is None or low_context is None:
            low_degree = degree if jacobian_degree is None else jacobian_degree
            print("Preparing Jacobian", low_degree, flush=True)
            state, context, factor = prepare_context(
                state, beta, degree=low_degree, storage=storage, dtn_degree=dtn_degree,
                samples=samples, jacobian_dtn_degree=jacobian_dtn_degree)
            jax.clear_caches()
            if jacobian_degree is not None:
                low_context = context
            if low_degree != degree:
                state, context = _extended_context(
                    state, low_context, degree=degree, storage=storage,
                    dtn_degree=dtn_degree, samples=samples)
        else:
            state, context = _extended_context(
                state, low_context, degree=degree, storage=storage,
                dtn_degree=dtn_degree, samples=samples)
        for iteration in range(iterations):
            values = high_precision_residual(state, context)
            norm = sum(values * values).sqrt()
            print("degree", degree, "iteration", iteration, "finite_norm", float(norm),
                  "seconds", round(time.monotonic() - started, 2), flush=True)
            if threshold is not None and not norm.is_finite():
                raise RuntimeError(f"Nonfinite residual at correction degree {degree}.")
            if threshold is not None and norm < threshold:
                converged = True
                break
            correction = correction_with_low_lu(values, factor, len(state[0]), low_degree, degree)
            state = update_state(state, correction, context)
    if threshold is not None and not converged:
        if context is None:
            raise ValueError("At least one refinement stage is required to check a tolerance.")
        values = high_precision_residual(state, context)
        norm = sum(values * values).sqrt()
        if not norm.is_finite() or not norm < threshold:
            raise RuntimeError(
                f"Correction degree {degree} did not reach residual tolerance {threshold} "
                f"after {iterations} iterations; final residual: {norm}.")
    return state


def load_state(path, initial_degree=None):
    """Load float or decimal NPZ data, normalize geometry, and optionally trim noise."""
    with np.load(path) as data:
        state = tuple(np.array([arb(str(x)) if isinstance(x, str) else arb(float(x))
                                for x in data[key].ravel()], dtype=object).reshape(data[key].shape)
                      for key in ("points", "alpha", "frames", "coefficients"))
    points, alpha, frames, coefficients = state
    points = normalize(points)
    first = normalize(frames[:, 0] - points * np.sum(points * frames[:, 0], axis=1, keepdims=True))
    frames = np.stack((first, np.cross(points, first)), axis=1)
    if initial_degree is not None:
        coefficients[:, 2 * initial_degree + 1:] = arb(0)
    return points, alpha, frames, coefficients


def _decimal_arrays(state):
    digits = max(70, ceil(ctx.prec * log10(2)) + 10)
    return [np.array([x.mid().str(digits, radius=False) for x in values.ravel()]).reshape(values.shape)
            for values in state]


def save_state(path, state):
    """Store decimal midpoints without conversion through float64."""
    np.savez(path, **dict(zip(("points", "alpha", "frames", "coefficients"), _decimal_arrays(state))))


def export_candidate(path, state):
    """Write the certificate's candidate JSON, with exact decimal input strings."""
    data = {key: values.tolist() for key, values in
            zip(("points", "r", "frames", "coefficients"), _decimal_arrays(state))}
    Path(path).write_text(json.dumps(data, indent=2) + "\n")
