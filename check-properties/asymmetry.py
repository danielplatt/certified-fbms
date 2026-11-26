"""Certify that the selected area vectors have unique norms and are linearly independent.

Run from the repository root with python check-properties/asymmetry.py.
"""

import json
from pathlib import Path
import sys

import numpy as np
from flint import arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from certificate.util.arithmetic import cross, endpoint, record, upper
from certificate.util.input import FOLDER, input_hashes, load_candidate_coefficients, load_settings, read_result

selected_indices = {36, 42, 53}  # One-based boundary component labels.


def area_vector(coefficients):
    """Compute A(P_k) from its real orthonormal Fourier coefficients."""
    vector = np.full(3, arb(0), dtype=object)
    for n, (a, b) in enumerate(zip(coefficients[1::2], coefficients[2::2]), start=1):
        vector += n * cross(a, b)
    return vector


def run(case="b61"):
    ctx.prec = load_settings(case)["precision"]
    hashes = input_hashes(case)
    results = HERE / "results"
    spectral = read_result(results / f"{case}_scalar_index.json", hashes)
    speed = endpoint(spectral, "P_prime_Linf_upper")
    epsilon_gamma = endpoint(spectral, "epsilon_gamma_upper")
    c_d = upper(arb.pi() * (1 + speed) * epsilon_gamma)

    _, coefficients = load_candidate_coefficients(FOLDER / f"input_data/{case}_candidate.json")
    vectors = {k: area_vector(row) for k, row in enumerate(coefficients, start=1)}
    norms = {k: (vector @ vector).sqrt() for k, vector in vectors.items()}
    gaps = [(norms[i] - norm_j).abs_lower()
            for i in selected_indices for j, norm_j in norms.items() if j != i]
    if not all(gap > 2 * c_d for gap in gaps):
        raise ArithmeticError("Could not separate all selected area-vector norms by more than 2*c_d")
    min_gap = min(gaps)

    indices = sorted(selected_indices)
    error = arb(0, c_d)
    rows = [[coordinate + error for coordinate in vectors[k]] for k in indices]
    determinant = arb_mat(rows).det()
    if determinant.contains(0):
        raise ArithmeticError(f"Could not certify linear independence: determinant {determinant}")

    result = {"inputs_sha256": hashes, "selected_indices": indices,
              "bounds": {"c_d": record(c_d), "min_norm_gap_lower": record(min_gap),
                         "determinant": record(determinant)}}
    (results / f"{case}_asymmetry.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"c_d = {c_d}")
    print(f"Minimum norm gap >= {min_gap}")
    print(f"Determinant = {determinant}")
    return result


if __name__ == "__main__":
    run()
