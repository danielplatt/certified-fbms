"""Verified fifth eigenvalue of a symmetric interval matrix, using INTLAB or Arb."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from flint import arb, arb_mat
from scipy.io import loadmat, savemat

from certificate.util.arithmetic import upper
from certificate.util.intlab import binary64_enclosure

HERE = Path(__file__).resolve().parent


def _arb_bounds(low, high):
    lower = arb_mat(low.tolist())
    half_width = (arb_mat(high.tolist()) - lower) / 2
    # eig(multiple=True) encloses the full spectrum, counting multiplicities.
    spectrum = (lower + half_width).eig(multiple=True)
    assert len(spectrum) == len(low) and all(z.is_finite() for z in spectrum)
    fifth = sorted(z.real.lower() for z in spectrum)[4]
    # For a symmetric perturbation its maximum absolute row sum bounds its norm.
    row_sums = half_width * arb_mat([[1]] * len(low))
    return fifth, max(upper(s) for s in row_sums.entries())


def _intlab_bounds(input_path, output_path):
    matlab = shutil.which("matlab")
    if not matlab:
        return None
    folder, source, output = (str(p).replace("'", "''") for p in (HERE, input_path, output_path))
    command = f"addpath('{folder}'); fifth_eigenvalue('{source}','{output}');"
    args = [matlab, "-nojvm", "-sd", str(HERE.parents[1]), "-batch", command]
    with subprocess.Popen(args) as process:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            # Once INTLAB signals readiness, give its verification time to finish.
            if not output_path.exists():
                process.kill()
        status = process.wait()
    if not output_path.exists():
        return None
    if status:
        raise subprocess.CalledProcessError(status, args)
    result = loadmat(output_path)
    if result["intlab_available"].item():
        return arb(result["midpoint_fifth_lower"].item()), arb(result["matrix_roundoff_upper"].item())
    return None


def fifth_eigenvalue(matrix, *, enclosure_path=None):
    """Save outward endpoints A_lo, A_hi and bound the fifth eigenvalue from below."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 5:
        raise ValueError("Expected a square matrix of dimension at least five.")
    low, high = binary64_enclosure(matrix)
    low, high = np.maximum(low, low.T), np.minimum(high, high.T)
    if np.any(low > high):
        raise ValueError("The transposed entries do not enclose a common symmetric matrix.")

    target = Path(enclosure_path).resolve() if enclosure_path is not None else None
    folder = target.parent if target else HERE.parent / "results"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as work:
        source = Path(work) / "enclosure.mat"
        savemat(source, {"A_lo": low, "A_hi": high})
        bounds = _intlab_bounds(source, Path(work) / "verified.mat")
        method = "INTLAB" if bounds is not None else "Arb"
        fifth, radius = bounds if bounds is not None else _arb_bounds(low, high)
        if target:
            source.replace(target)
    return method, {"midpoint_fifth_lower": fifth, "matrix_roundoff_upper": radius,
                    "fifth_eigenvalue_lower": (fifth - radius).lower()}
