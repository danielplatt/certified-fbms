"""Certify the scalar spectral index and nullity of the free boundary immersion.

Run from the repository root with python check-properties/bound_spectral_index.py.
"""

import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from flint import arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from certificate.util import fourier
from certificate.util.appendix_bounds import collar_bound, dtn_difference_bounds, normalization_errors
from certificate.util.arithmetic import endpoint, record, upper
from certificate.util.configuration import configuration_bounds
from certificate.util.input import (
    FOLDER, fixed_point_result, input_hashes, load_candidate_coefficients, load_settings, read_result,
)
from certificate.util.mfs import load_mfs

from util.scalar_dtn import scalar_dtn_matrix
from util.spectral_eigenvalue import fifth_eigenvalue
from util.spectral_weight import weight_estimates, weight_polynomial


def existence_constants(case, hashes, c0):
    """Return the radius, collar width, embedding, normalization and DtN bounds."""
    fixed = fixed_point_result(case, hashes)
    r = endpoint(fixed, "r")

    path = FOLDER / "results" / f"{case}_nonlinear_bounds.json"
    if path.is_file():
        nonlinear = read_result(path, hashes)
        return (r, endpoint(nonlinear, "omega", "lower"), endpoint(nonlinear, "c_infinity"),
                endpoint(nonlinear, "normalization_slope"), endpoint(nonlinear, "C_Lambda"))

    # The published area result records the same slope. The existence proof
    # certifies collars of the configured width throughout the perturbation ball.
    area = read_result(HERE / "results" / f"{case}_area.json", hashes)
    settings = fixed["settings"]
    r_star = arb(settings["nonlinear"]["r_star"])
    collar = collar_bound(c0, settings["omega"], r_star)
    configuration = configuration_bounds(c0, settings["free_coordinates"], r_star)
    C_Lambda = dtn_difference_bounds(configuration["C_c"], collar)["C_Lambda"]
    omega = collar["omega"].lower()
    c_infinity = upper((1 / (2 * arb.pi().tanh())).sqrt())
    return r, omega, c_infinity, endpoint(area, "normalization_slope"), C_Lambda


def coordinate_gram_bound(coefficients, r, delta):
    r"""Enclose \int PP^T d theta-r^2(1+delta)I and bound its smallest eigenvalue below."""
    # Parseval in the real orthonormal basis on all circles.
    rows = arb_mat(coefficients.reshape(-1, 3).tolist())
    gram = rows.transpose() * rows
    for i in range(3):
        gram[i, i] -= r**2 * (1 + delta)
    lower = min((gram[i, i] - sum(gram[i, j].abs_upper() for j in range(3) if j != i)).lower()
                for i in range(3))
    if not lower > 0:
        raise ArithmeticError("Could not certify positivity of the shifted coordinate Gram matrix.")
    return gram, lower


def run(case="b61", N=1):
    if not __debug__:
        raise RuntimeError("The certificate requires Python assertions.")
    if not isinstance(N, int) or N < 0:
        raise ValueError("The Fourier cutoff must be a nonnegative integer.")
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    hashes = input_hashes(case)
    c0, coefficients = load_candidate_coefficients(FOLDER / f"input_data/{case}_candidate.json")
    r, omega, c_infinity, slope, C_Lambda = existence_constants(case, hashes, c0)
    P = fourier.from_real_coefficients(coefficients)
    normalization = normalization_errors(P)
    delta = normalization["delta"]
    gram, lower = coordinate_gram_bound(coefficients, r, delta)
    gamma0_minus_P = normalization["gamma0_minus_P_H2"]
    # eqn:spectral-weight-error bounds the derivative error for the true trace.
    epsilon_gamma = upper(c_infinity * (gamma0_minus_P + slope * r))
    derivative = fourier.differentiate(P)
    speed_squared = fourier.dot(derivative, derivative)
    speed = upper(max(fourier.coefficient_l1(speed_squared)).sqrt())
    a_N = ((N + 1) * (omega * (N + 1)).tanh() - speed - epsilon_gamma).lower()
    if not a_N > 0:
        raise ArithmeticError(f"Could not certify a positive high-mode bound at N={N}.")

    field = load_mfs(FOLDER / f"input_data/{case}_mfs.json")
    print("Enclosing the boundary weight and low/high coupling", flush=True)
    p = weight_polynomial(c0, P, field, settings["N"])
    multiplication, weight = weight_estimates(speed_squared, p, N, omega, epsilon_gamma)

    # Scalar fits only need the low input modes. Their measured trace errors
    # (including the omitted tail) determine whether these degrees suffice.
    fit = {"fit_degree": N + 1, "fit_ratio": "0.1", "trace_degree": max(7, N + 1)}
    C_0 = upper(1 / omega)
    print("Assembling the scalar DtN matrix and enclosing its MFS error", flush=True)
    matrix, epsilon_N, trace_errors = scalar_dtn_matrix(c0, N, C_0, **fit)
    modes = 2 * N + 1
    for k, block in enumerate(multiplication):
        rows = slice(k * modes, (k + 1) * modes)
        matrix[rows, rows] -= block

    output = HERE / "results"
    output.mkdir(exist_ok=True)
    enclosure_path = output / f"{case}_scalar_N{N}.mat"
    print(f"Verifying the fifth eigenvalue of the {len(matrix)} x {len(matrix)} matrix", flush=True)
    method, eigenvalue = fifth_eigenvalue(matrix, enclosure_path=enclosure_path)
    geometry_error = upper(C_Lambda * r)
    b_N = (eigenvalue["fifth_eigenvalue_lower"] - epsilon_N - geometry_error - weight["epsilon_spec_upper"]).lower()
    margin = (a_N * b_N - weight["m_N_upper"]**2).lower()
    if not (b_N > 0 and margin > 0):
        raise ArithmeticError(f"Scalar spectral criterion failed: b_N={b_N}, margin={margin}")

    bounds = {"r_upper": r, "delta_upper": delta, "shifted_gram_eigenvalue_lower": lower,
              "omega_lower": omega, "c_infinity_upper": c_infinity, "normalization_slope_upper": slope,
              "gamma0_minus_P_H2_upper": gamma0_minus_P, "epsilon_gamma_upper": epsilon_gamma,
              "P_prime_Linf_upper": speed, "a_N_lower": a_N, **weight,
              "C_0_upper": C_0, "max_trace_error_L2_upper": max(trace_errors),
              "epsilon_N_upper": epsilon_N, "C_Lambda_upper": C_Lambda,
              "C_Lambda_r_upper": geometry_error, **eigenvalue,
              "b_N_lower": b_N, "a_N_b_N_minus_m_N_squared_lower": margin}
    result = {
        "inputs_sha256": hashes,
        "N": N,
        "matrix_dimension": len(matrix),
        "matrix_enclosure": enclosure_path.name,
        "basis_order": "circle, then constant/cos1/sin1/.../cosN/sinN",
        "scalar_mfs": fit,
        "fifth_eigenvalue_method": method,
        "bounds": {name: record(value) for name, value in bounds.items()},
        "shifted_coordinate_gram": [[record(gram[i, j]) for j in range(3)] for i in range(3)],
        # Positivity on a codimension-four subspace and the known directions:
        # Q(1,1) < 0, and the three independent coordinate traces lie in ker Q.
        "spectral_index": 1,
        "spectral_nullity": 3,
        "spectral_nullity_lower": 3,
    }
    with NamedTemporaryFile(mode="w", dir=output, delete=False) as summary:
        json.dump(result, summary, indent=2)
        summary.write("\n")
    Path(summary.name).replace(output / f"{case}_scalar_index.json")
    print(f"a_N >= {a_N.str(12)}, b_N >= {b_N.str(12)}, m_N <= {weight['m_N_upper'].str(12)}")
    print(f"a_N*b_N - m_N^2 >= {margin.str(12)}. Spectral index 1 and spectral nullity 3.")
    return result


if __name__ == "__main__":
    run()
