"""Finite scalar Dirichlet-to-Neumann matrix and its MFS trace error."""

import numpy as np

from certificate.bounds.linear import real_coefficients
from certificate.util import fourier
from certificate.util.appendix_bounds import dtn_polynomial, trace_mismatch
from certificate.util.arithmetic import norm, upper
from certificate.util.fit_mfs import MFSFitter


def scalar_dtn_matrix(c0, N, C_0, *, fit_degree=None, fit_ratio="0.1",
                      trace_degree=None, batch_size=24):
    """Return the symmetric MFS matrix, epsilon_N and its L2 trace errors in
    the circle-major real Fourier basis (eqn:spectral-low-mode-error)."""
    fit_degree = N + 1 if fit_degree is None else fit_degree
    trace_degree = max(7, fit_degree) if trace_degree is None else trace_degree
    if N < 0 or fit_degree < max(1, N) or trace_degree < N or batch_size < 1:
        raise ValueError("Invalid scalar DtN truncation or batch size.")
    if not C_0 > 0:
        raise ValueError("Expected a positive collar bound C_0.")
    fitter = MFSFitter(c0, fit_degree, fit_ratio, trace_degree)
    circles, count = len(c0["r"]), 2*N+1
    dimension = circles * count
    matrix = np.empty((circles, count, dimension), dtype=object)
    errors = []
    for start in range(0, dimension, batch_size):
        stop = min(start + batch_size, dimension)
        # Columns start:stop of the identity are the scalar inputs to this fit.
        basis = np.eye(dimension, stop - start, k=-start, dtype=object)
        targets = fourier.from_real_coefficients(basis.reshape(circles, count, stop - start))
        field, mfs = fitter.fit(targets)
        h = dtn_polynomial(targets, mfs)
        for circle in range(circles):
            coefficients = real_coefficients(h[circle:circle + 1], N).entries()
            matrix[circle, :, start:stop] = np.reshape(coefficients, (-1, count)).T

        for j in range(stop - start):
            trace = {"Pi_N_f_tilde": mfs["Pi_N_f_tilde"][:, :, j:j + 1]}
            tails = fitter.tail_bounds({"a": field["a"][:, j:j + 1]})
            mismatch = trace_mismatch(targets[:, :, j:j + 1], trace, tails)
            errors.append(mismatch["phi_minus_f_tilde_L2"])

    matrix = matrix.reshape(dimension, dimension)
    return (matrix + matrix.T) / 2, upper(C_0 * norm(errors)), errors
