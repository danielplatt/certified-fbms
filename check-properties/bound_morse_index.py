"""Certify the Morse index criterion in Lemma 6.8 (eqn:Lagrangian-index-criterion).

Run from the repository root with python check-properties/bound_morse_index.py.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from flint import arb, arb_mat, ctx
from scipy.io import loadmat
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from certificate.util.arithmetic import endpoint, record, upper
from certificate.util.input import FOLDER, fixed_point_result, input_hashes


def verify_negative_subspace(low, high, j, eta):
    """Certify that the j-th smallest eigenvalue of A is below -eta.

    Args:
        low: Symmetric binary64 matrix of entrywise lower bounds for A.
        high: Symmetric binary64 matrix of entrywise upper bounds for A.
        j: Number of eigenvalues to certify below -eta, counted with multiplicity.
            This is the dimension of the trial subspace (j = 3*b = 183 for b61).
        eta: Nonnegative Arb shift. The Morse certificate uses an upper bound
            for K*sqrt(1+N^2).

    Returns:
        A strictly negative Arb upper bound for the largest eigenvalue of
        W^T(A+eta I)W, where the columns of W are the j trial vectors.
    """
    if low.ndim != 2 or low.shape != high.shape or low.shape[0] != low.shape[1]:
        raise ValueError("Expected square endpoint matrices of the same size.")
    for matrix in (low, high):
        if matrix.dtype.kind != "f" or matrix.dtype.itemsize != 8 or not np.isfinite(matrix).all():
            raise ValueError("Expected finite binary64 endpoints.")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("Expected symmetric endpoint matrices.")
    if not np.all(low <= high):
        raise ValueError("Matrix interval has reversed endpoints.")
    if not 1 <= j <= len(low) or not (eta.is_finite() and eta >= 0):
        raise ValueError("Invalid subspace dimension or shift.")

    # The floating-point solve only chooses W. Its entries are then fixed dyadics.
    _, vectors = eigh(low, subset_by_index=(0, j - 1))
    W = arb_mat(vectors.tolist())
    A = arb_mat([[arb(float(a)).union(arb(float(b))) for a, b in zip(lo, hi)]
                 for lo, hi in zip(low, high)])
    for i in range(len(low)):
        A[i, i] += eta
    B = W.transpose() * (A * W)
    bound = max(upper(B[i, i] + sum(B[i, k].abs_upper() for k in range(j) if k != i))
                for i in range(j))
    # Strict negativity also proves rank(W) = j.
    if not bound < 0:
        raise ArithmeticError(f"Could not certify a negative shifted restriction: {bound}")
    return bound


def run(case="b61"):
    if not __debug__:
        raise RuntimeError("The certificate requires Python assertions.")
    hashes = input_hashes(case)
    fixed = fixed_point_result(case, hashes)
    settings = fixed["settings"]
    N = settings["linear"]["N"]
    candidate = json.loads((FOLDER / f"input_data/{case}_candidate.json").read_text())
    b = len(candidate["r"])
    j = 3 * b
    dimension = 2 * b * (2 * N + 1) + j - 3
    path = FOLDER / "results" / "linear" / case / "A_enclosure.mat"
    data = path.read_bytes()
    matrix = loadmat(BytesIO(data), variable_names=["A_lo", "A_hi"])
    if matrix["A_lo"].shape != (dimension, dimension):
        raise ValueError(f"Expected a {dimension} x {dimension} low-mode Hessian enclosure.")
    with ctx.workprec(settings["precision"]):
        K = endpoint(fixed, "K")
        eta = upper(K * arb(1 + N**2).sqrt())
        bound = verify_negative_subspace(matrix["A_lo"], matrix["A_hi"], j, eta)
        result = {
            "inputs_sha256": hashes, "matrix_sha256": sha256(data).hexdigest(),
            "b": b, "N": N, "j": j, "matrix_dimension": dimension,
            "bounds": {"K_upper": record(K), "eta_upper": record(eta),
                       "restricted_shifted_form_upper": record(bound)},
            "lagrangian_index_lower": j,
        }
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    (output / f"{case}_morse_index.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Shifted restriction has Gershgorin upper bound {bound.str(12)}.")
    print(f"lambda_{j}(A) + K sqrt(1+N^2) < 0. True Lagrangian Hessian index >= {j}.")
    return result


if __name__ == "__main__":
    run()
