"""Lower bound for the fifth eigenvalue of a symmetric interval matrix using Arb."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from flint import arb_mat
from scipy.io import savemat

from certificate.util.arithmetic import binary64_enclosure, upper


def fifth_eigenvalue(matrix, *, enclosure_path=None):
    """Bound the fifth eigenvalue from below and optionally save endpoints A_lo, A_hi."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 5:
        raise ValueError("Expected a square matrix of dimension at least five.")
    low, high = binary64_enclosure(matrix)
    low, high = np.maximum(low, low.T), np.minimum(high, high.T)
    if np.any(low > high):
        raise ValueError("The transposed entries do not enclose a common symmetric matrix.")

    lower = arb_mat(low.tolist())
    half_width = (arb_mat(high.tolist()) - lower) / 2
    # eig(multiple=True) encloses the full spectrum, counting multiplicities.
    spectrum = (lower + half_width).eig(multiple=True)
    assert len(spectrum) == len(low) and all(z.is_finite() for z in spectrum)
    fifth = sorted(z.real.lower() for z in spectrum)[4]
    # For a symmetric perturbation its maximum absolute row sum bounds its norm.
    row_sums = half_width * arb_mat([[1]] * len(low))
    radius = max(upper(s) for s in row_sums.entries())

    if enclosure_path is not None:
        target = Path(enclosure_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as work:
            source = Path(work) / "enclosure.mat"
            savemat(source, {"A_lo": low, "A_hi": high})
            source.replace(target)
    return {
        "midpoint_fifth_lower": fifth,
        "matrix_roundoff_upper": radius,
        "fifth_eigenvalue_lower": (fifth - radius).lower(),
    }
