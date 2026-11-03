"""Dirichlet-to-Neumann map returning sin(alpha) times the outward normal derivative."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve
import numpy as np
from scipy import linalg


def fourier_basis(theta, degree, *, arithmetic="float64"):
    """Evaluate the real Fourier basis at the supplied angles.

    Args:
        theta: One-dimensional array of angles in radians, shape (samples,).
            For a single angle, supply a length-one array.
        degree: Maximum Fourier frequency, a nonnegative integer.
        arithmetic: ``"float64"`` for JAX, or ``"arb"`` for Arb object arrays
            at the caller's working precision.

    Returns:
        An array of shape (samples, 2*degree + 1), one row per angle.
        Columns are 1/sqrt(2*pi), followed by cos(k*theta)/sqrt(pi) and
        sin(k*theta)/sqrt(pi) for k = 1, ..., degree. These basis functions
        are orthonormal for the measure dtheta on [0, 2*pi].
    """
    if arithmetic == "arb":
        from flint import arb

        basis = np.empty((len(theta), 2 * degree + 1), dtype=object)
        root_pi = arb.pi().sqrt()
        basis[:, 0] = 1 / (2 * arb.pi()).sqrt()
        for row, angle in enumerate(theta):
            for mode in range(1, degree + 1):
                sine, cosine = (angle * mode).sin_cos()
                basis[row, 2 * mode - 1] = cosine / root_pi
                basis[row, 2 * mode] = sine / root_pi
        return basis
    if arithmetic != "float64":
        raise ValueError("arithmetic must be 'float64' or 'arb'")
    modes = jnp.arange(1, degree + 1)
    oscillations = jnp.stack((jnp.cos(theta[:, None] * modes),
                             jnp.sin(theta[:, None] * modes)), axis=2)
    return jnp.concatenate((jnp.ones((len(theta), 1)) / jnp.sqrt(2 * jnp.pi),
                            oscillations.reshape(len(theta), -1) / jnp.sqrt(jnp.pi)), axis=1)


def dtn(points, alpha, frames, values, *, degree=12, arithmetic="float64"):
    """Approximate the DtN map on sampled boundary data.

    The domain is the unit sphere with b open spherical caps removed; the caps
    have disjoint closures. Boundary i is parametrised by
        cos(alpha[i])*points[i] + sin(alpha[i])*(
            cos(theta)*frames[i, 0] + sin(theta)*frames[i, 1]).

    Args:
        points: Unit centres of the removed caps, shape (b, 3).
        alpha: Angular radii of the caps in (0, pi), shape (b,), in radians.
        frames: Orthonormal tangent frames at ``points``, shape (b, 2, 3),
            with the two frame vectors stored as rows.
        values: Real Dirichlet data evaluated at theta = 2*pi*j/samples,
            j = 0, ..., samples - 1, on each boundary. Shape (b, samples) for
            scalar data or (b, samples, components) for vector data. These are
            sampled function values, not Fourier coefficients. In ``solve``,
            they are the coordinates of the trial image boundary curves.
            The sample count must exceed 2*degree to resolve the retained modes.
        degree: Fourier degree up to which the coupled DtN correction to the
            model operator |D| is computed; a nonnegative integer, default 12.
        arithmetic: ``"float64"`` for differentiable JAX arithmetic, or
            ``"arb"`` for Arb residual evaluation at the caller's precision.
            The Arb linear solves are approximate, without error bounds.

    Returns:
        An array with the same shape as ``values``, approximating
        sin(alpha[i])*du/dnu at the same boundary samples. Here u is the
        componentwise harmonic extension of ``values`` into the domain, and
        nu points outward from the domain into the removed caps. Since
        ds = sin(alpha[i])*dtheta, the angular integral of sin(alpha[i])*du/dnu
        equals the arclength integral of du/dnu around boundary i. This is the
        normal flux of grad(u), since du/dnu = grad(u) dot nu. For the returned
        array ``result``, this integral is approximated by
            (2*pi/samples)*result[i].sum(axis=0).

    The model |D| multiplies angular Fourier mode k by |k| independently on
    each circle; it is the DtN map for a single circular hole. The
    coupled correction accounts for interactions between circles using input
    and output modes up to ``degree``. Higher modes on the sampling grid retain
    the model multiplier; the output is not truncated to ``degree``.

    The function converts between sampled values and Fourier coefficients
    internally. The sample count controls the resolution of this conversion
    independently of ``degree``. In JAX mode, geometry and boundary values
    are differentiable. Select the arithmetic mode before tracing.
    """
    if arithmetic not in ("float64", "arb"):
        raise ValueError("arithmetic must be 'float64' or 'arb'")
    use_arb = arithmetic == "arb"
    xp = np if use_arb else jnp
    if use_arb:
        from flint import acb, arb, arb_mat
    else:
        points, alpha, frames, values = map(jnp.asarray, (points, alpha, frames, values))
    circles, samples = values.shape[:2]
    modes = 2 * degree + 1
    data = values.reshape(circles, samples, -1)
    components = data.shape[2]
    if use_arb:
        weight = 2 * arb.pi() / samples
        theta = np.asarray([weight * index for index in range(samples)], dtype=object)
    else:
        weight = 2 * jnp.pi / samples
        theta = 2 * jnp.pi * jnp.arange(samples) / samples
    basis = fourier_basis(theta, degree, arithmetic=arithmetic)
    if use_arb:
        coefficients = weight * matmul(basis.T, data.transpose(1, 0, 2).reshape(samples, -1))
        coefficients = coefficients.reshape(2 * degree + 1, circles, components).transpose(1, 0, 2)
    else:
        coefficients = weight * jnp.einsum("nt,bnc->btc", basis, data)
    rhs = coefficients.reshape(circles * (2 * degree + 1), -1)

    trace, _ = _assemble_dtn(points, alpha, frames, degree, arithmetic=arithmetic,
                            include_flux=False)
    if use_arb:
        factor = linalg.lu_factor(np.asarray(trace, dtype=float), check_finite=False)
        matrix = arb_mat(trace.tolist())
        del trace
        direct = solve(matrix, rhs, factor=factor)
    else:
        factor = lu_factor(trace)
        direct = lu_solve(factor, rhs)
    low_modes = xp.tile(xp.concatenate((xp.zeros(1, dtype=int),
                                       xp.repeat(xp.arange(1, degree + 1), 2))), circles)
    # C=-n Z+2n+Q, where Q has only circle-constant entries. Apply the
    # symmetrized map minus n without constructing the dense flux matrix C.
    Qdirect = xp.zeros_like(rhs)
    Qdirect = _set(Qdirect, 0, -2 * xp.sum(direct[modes::modes], axis=0), use_arb)
    Qdirect = _set(Qdirect, slice(modes, None, modes), 2 * direct[modes::modes], use_arb)
    transposed_rhs = 2 * low_modes[:, None] * rhs
    transposed_rhs = _set(transposed_rhs, slice(modes, None, modes),
                          transposed_rhs[modes::modes] + 2 * (rhs[modes::modes] - rhs[0]), use_arb)
    if use_arb:
        transposed = solve(matrix, transposed_rhs, factor=factor, transpose=True)
        del matrix, factor
    else:
        transposed = lu_solve(factor, transposed_rhs, trans=1)
    correction = (low_modes[:, None] * (direct - 2 * rhs)
                  + (Qdirect + transposed) / 2).reshape(coefficients.shape)

    if use_arb:
        result = matmul(basis, correction.transpose(1, 0, 2).reshape(2 * degree + 1, -1))
        result = result.reshape(samples, circles, components).transpose(1, 0, 2)
        frequencies = [min(index, samples - index) for index in range(samples)]
        for circle in range(circles):
            for component in range(components):
                transformed = acb.dft(data[circle, :, component].tolist())
                principal = acb.dft([frequency * value for frequency, value
                                     in zip(frequencies, transformed)], inverse=True)
                result[circle, :, component] += np.asarray([value.real for value in principal],
                                                            dtype=object)
    else:
        frequencies = jnp.abs(jnp.fft.fftfreq(samples, 1 / samples))
        principal = jnp.fft.ifft(frequencies[None, :, None]
                                 * jnp.fft.fft(data, axis=1), axis=1).real
        result = principal + jnp.einsum("nt,btc->bnc", basis, correction)
    return result.reshape(values.shape)


def matmul(first, second):
    """Multiply real Arb object arrays using FLINT's dense matrix arithmetic."""
    from flint import arb_mat

    product = arb_mat(first.tolist()) * arb_mat(second.tolist())
    return np.asarray(product.tolist(), dtype=object)


def solve(matrix, rhs, *, factor=None, transpose=False, method="refined"):
    """Solve an Arb system approximately, without interval certification.

    The default uses a float64 LU and four Arb residual corrections. ``factor``
    may supply that LU. ``method="arb"`` uses FLINT's approximate solve instead.
    ``matrix`` may be an object array or an existing ``arb_mat``; the latter
    is reused. ``transpose=True`` solves with its transpose and the same LU.
    """
    from flint import arb_mat

    left = matrix if isinstance(matrix, arb_mat) else arb_mat(matrix.tolist())
    if transpose:
        left = left.transpose()
    right = arb_mat(rhs.tolist())
    if method == "arb":
        result = left.solve(right, algorithm="approx")
    else:
        if factor is None:
            values = matrix.tolist() if isinstance(matrix, arb_mat) else matrix
            factor = linalg.lu_factor(np.asarray(values, dtype=float), check_finite=False)
        result = arb_mat(linalg.lu_solve(factor, np.asarray(rhs, dtype=float),
                                       trans=int(transpose), check_finite=False).tolist())
        for _ in range(4):
            residual = right - left * result
            correction = linalg.lu_solve(factor, np.asarray(residual.tolist(), dtype=float),
                                         trans=int(transpose), check_finite=False)
            result = (result + arb_mat(correction.tolist())).mid()
    return np.asarray(result.tolist(), dtype=object)


def _scan(function, initial, values, use_arb):
    """Run the same recurrence with JAX arrays or Arb object arrays."""
    if not use_arb:
        return jax.lax.scan(function, initial, values)
    results = []
    for value in values:
        initial, result = function(initial, value)
        results.append(result)
    return initial, np.stack(results)


def _set(array, index, value, use_arb):
    if use_arb:
        array[index] = value
        return array
    return array.at[index].set(value)


def _parts(values, use_arb):
    if use_arb:
        real = np.array([z.real for z in values.flat], dtype=object)
        imaginary = np.array([z.imag for z in values.flat], dtype=object)
        return real.reshape(values.shape), imaginary.reshape(values.shape)
    return values.real, values.imag


def _assemble_dtn(points, alpha, frames, degree, *, arithmetic="float64", include_flux=True):
    """Assemble analytic multipole Fourier traces and fluxes.

    A source's stereographic coordinate on a boundary is (a+b*v)/(1+c*v),
    where v=exp(-i*theta). Successive powers are expanded by multiplying the
    preceding Taylor series by a+b*v and dividing recursively by 1+c*v.

    Both arithmetic modes use the same Taylor recurrence. The default returns
    differentiable JAX arrays; ``arithmetic="arb"`` accepts Arb geometry and
    returns object arrays at the caller's ``flint.ctx.prec``. Select the mode
    before JAX tracing. As elsewhere in this numerical solver, Arb inputs are
    assumed to satisfy the unit-vector and orthonormal-frame conventions;
    this assembly does not certify those hypotheses.
    With ``include_flux=False``, return ``(trace, None)`` without allocating flux.
    """
    if arithmetic not in ("float64", "arb"):
        raise ValueError("arithmetic must be 'float64' or 'arb'")
    use_arb = arithmetic == "arb"
    xp = np if use_arb else jnp
    circles, modes = len(alpha), 2 * degree + 1
    if use_arb:
        from flint import acb, arb

        points, alpha, frames = (np.asarray(x, dtype=object) for x in (points, alpha, frames))
        radii = np.array([(a / 2).tan() for a in alpha], dtype=object)
        vectors = np.array([[acb(x, y) for x, y in zip(f[0], f[1])]
                            for f in frames], dtype=object)
        zero, one, root_two = acb(0), arb(1), arb(2).sqrt()
        log = lambda x: np.array([v.log() for v in x.flat], dtype=object).reshape(x.shape)
    else:
        points, alpha, frames = map(jnp.asarray, (points, alpha, frames))
        radii = jnp.tan(alpha / 2)
        vectors = frames[:, 0] + 1j * frames[:, 1]
        zero, one, root_two = 0j, 1., jnp.sqrt(2.)
        log = jnp.log

    diagonal = xp.eye(circles, dtype=bool)
    # The diagonal is supplied exactly below; never evaluate its singular formula.
    denominator = xp.where(diagonal, one, 1 - points @ points.T)
    a = radii[None, :] * (points @ vectors.T) / denominator
    b = radii[:, None] * radii[None, :] * (vectors @ vectors.T) / denominator
    c = -radii[:, None] * (vectors @ points.T) / denominator
    a, b, c = (xp.where(diagonal, zero, x) for x in (a, b, c))
    means = -log(xp.where(diagonal, 2 * radii[:, None] ** 2, denominator))

    def assemble_circle(circle):
        row_a, row_b, row_c = a[circle], b[circle], c[circle]
        constant = means[circle] - means[circle, 0]
        constant = _set(constant, 0, one, use_arb)
        if degree == 0:
            return constant[None, :]

        zeros = xp.full((circles,), zero)
        previous = xp.concatenate((xp.full((1, circles), one),
                                   xp.full((degree, circles), zero)))

        def next_power(previous, unused):
            rhs = row_a * previous + row_b * xp.concatenate((zeros[None], previous[:-1]))

            def next_coefficient(last, value):
                value = value - row_c * last
                return value, value

            _, coefficients = _scan(next_coefficient, zeros, rhs, use_arb)
            return coefficients, coefficients

        _, coefficients = _scan(next_power, previous, xp.arange(degree), use_arb)
        # Axes: source power, target frequency, source circle.
        real, imaginary = _parts(coefficients, use_arb)
        mean_columns = root_two * xp.stack((real[:, 0], imaginary[:, 0]), axis=-1)
        mean_columns = mean_columns.transpose(1, 0, 2).reshape(1, circles, 2 * degree)
        blocks = xp.stack((xp.stack((real[:, 1:], imaginary[:, 1:]), axis=-1),
                           xp.stack((imaginary[:, 1:], -real[:, 1:]), axis=-1)), axis=-2)
        # Interleave target cosine/sine rows and source cosine/sine columns.
        blocks = blocks.transpose(1, 3, 2, 0, 4).reshape(2 * degree, circles, 2 * degree)
        multipoles = xp.concatenate((mean_columns, blocks))
        own = one * xp.concatenate((xp.zeros((1, 2 * degree)), xp.eye(2 * degree)))
        multipoles = xp.where((xp.arange(circles) == circle)[None, :, None],
                              own[:, None, :], multipoles)

        frequencies = xp.arange(1, degree + 1)
        logarithms = (-row_c[None, :]) ** frequencies[:, None] / frequencies[:, None]
        logarithms = root_two * (logarithms - logarithms[:, :1])
        real, imaginary = _parts(logarithms, use_arb)
        log_columns = xp.stack((real, imaginary), axis=1).reshape(2 * degree, circles)
        log_columns = xp.concatenate((constant[None, :], log_columns))
        return xp.concatenate((log_columns[:, :, None], multipoles), axis=2).reshape(modes, -1)

    if use_arb:
        trace = np.concatenate([assemble_circle(i) for i in range(circles)])
    else:
        trace = jax.lax.map(assemble_circle, jnp.arange(circles)).reshape(circles * modes, -1)
    if not include_flux:
        return trace, None
    frequencies = xp.tile(xp.concatenate((xp.zeros(1, dtype=int),
                                         xp.repeat(xp.arange(1, degree + 1), 2))), circles)
    flux = -frequencies[:, None] * trace
    indices = xp.arange(circles * modes)
    flux = _set(flux, (indices, indices), flux[indices, indices] + 2 * frequencies, use_arb)
    rows, columns = xp.arange(circles)[:, None], xp.arange(1, circles)[None, :]
    values = 2 * (rows == columns).astype(int) - 2 * (rows == 0).astype(int)
    flux = _set(flux, (rows * modes, columns * modes), one * values, use_arb)
    return trace, flux


def _harmonic_traces(points, alpha, frames, circle, theta, basis):
    """Evaluate logarithmic differences and circle multipoles on one boundary."""
    sine, cosine = jnp.sin(alpha[circle]), jnp.cos(alpha[circle])
    radial = (jnp.cos(theta)[:, None] * frames[circle, 0]
              + jnp.sin(theta)[:, None] * frames[circle, 1])
    boundary = cosine * points[circle] + sine * radial
    normal = sine * (sine * points[circle] - cosine * radial)

    denominator = 1 - boundary @ points.T
    denominator = denominator.at[:, circle].set(2 * jnp.sin(alpha[circle] / 2) ** 2)
    complex_frames = frames[:, 0] + 1j * frames[:, 1]
    numerator = boundary @ complex_frames.T
    density = normal @ points.T
    zeta = jnp.tan(alpha / 2) * numerator / denominator
    dzeta = jnp.tan(alpha / 2) * (normal @ complex_frames.T / denominator
                                + numerator * density / denominator ** 2)
    logs, dlogs = -jnp.log(denominator), density / denominator
    dlogs = dlogs.at[:, circle].set(1 + cosine)
    constant_trace = (logs - logs[:, :1]) / jnp.sqrt(2 * jnp.pi)
    constant_flux = (dlogs - dlogs[:, :1]) / jnp.sqrt(2 * jnp.pi)
    constant_trace = constant_trace.at[:, 0].set(1 / jnp.sqrt(2 * jnp.pi))
    constant_flux = constant_flux.at[:, 0].set(0)

    modes = jnp.arange(1, (basis.shape[1] + 1) // 2)
    powers = zeta[:, :, None] ** modes / jnp.sqrt(jnp.pi)
    derivative = (modes * zeta[:, :, None] ** (modes - 1)
                  * dzeta[:, :, None] / jnp.sqrt(jnp.pi))
    nonconstant_trace = jnp.stack((powers.real, powers.imag), axis=3)
    nonconstant_trace = nonconstant_trace.reshape(len(theta), len(alpha), -1)
    nonconstant_flux = jnp.stack((derivative.real, derivative.imag), axis=3)
    nonconstant_flux = nonconstant_flux.reshape(len(theta), len(alpha), -1)
    # Own-circle Fourier modes are exact, avoiding cancellation in their flux.
    nonconstant_trace = nonconstant_trace.at[:, circle].set(basis[:, 1:])
    nonconstant_flux = nonconstant_flux.at[:, circle].set(basis[:, 1:] * jnp.repeat(modes, 2))
    trace = jnp.concatenate((constant_trace[:, :, None], nonconstant_trace), axis=2)
    flux = jnp.concatenate((constant_flux[:, :, None], nonconstant_flux), axis=2)
    return trace.reshape(len(theta), -1), flux.reshape(len(theta), -1)
