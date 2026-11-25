"""Enclose the area of the certified free boundary minimal immersion.

Run from the repository root with python check-properties/area.py.
"""

import json
from pathlib import Path
import sys

import numpy as np
from flint import acb, arb, ctx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certificate.bounds import nonlinear
from certificate.util import fourier
from certificate.util.arithmetic import cross, record, upper
from certificate.util.frame import _real_samples
from certificate.util.input import FOLDER, input_hashes, load_candidate, load_settings


def speed_approximation(P, degree, samples):
    """Choose a real polynomial s from trapezoidal samples of |P x P'|/|P|²."""
    assert 0 <= degree and 2 * max(degree, fourier.degree(P)) < samples
    points = _real_samples(P, samples)
    tangents = _real_samples(fourier.differentiate(P), samples)
    s = np.empty((len(P), 2 * degree + 1), dtype=object)
    for k in range(len(P)):
        speeds = []
        for p, tangent in zip(points[k], tangents[k]):
            normal = cross(p, tangent)
            speeds.append(np.dot(normal, normal).sqrt() / np.dot(p, p))
        transform = acb.dft(speeds)
        s[k, degree] = acb((transform[0].real / samples).mid())
        for n in range(1, degree + 1):
            value = (transform[n] / samples).mid()
            s[k, degree + n] = value
            s[k, degree - n] = value.conjugate()
    return s


def circle_lower_bounds(f):
    """Lower bounds for a real polynomial from its mean and nonconstant modes."""
    constant = fourier.degree(f)
    tail = f.copy()
    tail[:, constant] = acb(0)
    return np.array([value.real.lower() for value in f[:, constant]]) - fourier.coefficient_l1(tail)


def speed_error_L2(P, s, panels):
    """Bound the L² norm of R = |P x P'|/|P|² - s by the mean value inequality."""
    assert panels > 0
    normal = fourier.cross(P, fourier.differentiate(P))
    A, B = fourier.dot(normal, normal), fourier.dot(P, P)
    u = fourier.product(B, s)
    # Form J by full convolution so that the cancellation in A - u² is retained.
    # R = J/[B(sqrt(A)+u)], R' = J'/(2 B sqrt(A)) - R (u'/sqrt(A) + B'/B).
    J = fourier.add(A, -fourier.product(u, u))
    a_min, b_min, u_min = (circle_lower_bounds(f) for f in (A, B, u))
    assert all(a_min > 0) and all(b_min > 0)
    root_min = np.sqrt(a_min)
    assert all(root_min + u_min > 0)
    residual = fourier.coefficient_l1(J) / (b_min * (root_min + u_min))
    dJ, du, dB = (fourier.coefficient_l1(fourier.differentiate(f)) for f in (J, u, B))
    derivative = dJ / (2 * b_min * root_min) + residual * (du / root_min + dB / b_min)

    half_width = arb.pi() / panels
    squares = arb(0)
    for j in range(panels):
        midpoint = (2 * j + 1) * half_width
        speed = np.sqrt(fourier.evaluate(A, midpoint)) / fourier.evaluate(B, midpoint)
        error = abs(speed - fourier.evaluate(s, midpoint)) + half_width * derivative
        squares += sum(value.abs_upper()**2 for value in error)
    return upper((2 * half_width * squares).sqrt())


def certified_perturbation(case, hashes):
    """Read the existence radius and the boundary normalization slope for this input."""
    results = FOLDER / "results"
    filename = f"{case}_fixed_point_bounds.json"
    fixed_path = results / filename
    if not fixed_path.exists():
        fixed_path = FOLDER / "example_output" / filename
    if not fixed_path.is_file():
        raise FileNotFoundError(f"Missing {filename}. Run python certificate/certify.py first.")
    fixed = json.loads(fixed_path.read_text())
    if fixed["inputs_sha256"] != hashes or fixed["fixed_point_inequalities_pass"] is not True:
        raise ValueError("The fixed-point certificate must verify existence for the current inputs.")

    nonlinear_path = results / f"{case}_nonlinear_bounds.json"
    if nonlinear_path.exists():
        bounds = json.loads(nonlinear_path.read_text())
    else:
        results.mkdir(exist_ok=True)
        bounds = nonlinear.run_certificate(case)
    if bounds["inputs_sha256"] != hashes:
        raise ValueError("The nonlinear bounds must correspond to the current inputs.")

    def endpoint(result, name):
        mantissa, exponent = result["bounds"][name]["upper_dyadic"]
        return arb((int(mantissa), exponent))

    return endpoint(fixed, "r"), endpoint(bounds, "normalization_slope")


def run(case="b61", degree=24, samples=512, panels=8):
    ctx.prec = load_settings(case)["precision"]
    hashes = input_hashes(case)
    r, slope = certified_perturbation(case, hashes)
    _, P = load_candidate(FOLDER / f"input_data/{case}_candidate.json")
    s = speed_approximation(P, degree, samples)
    error = speed_error_L2(P, s, panels)
    measure_sqrt = (2 * arb.pi() * len(P)).sqrt()
    length = sum(fourier.integrate(s)) + arb(0, upper(measure_sqrt * error))
    # 2|n| <= 1+n² gives ||f'||_2 <= ||f||_H²/2. Area is half the true length.
    length_change = upper(measure_sqrt * slope * r / 2)
    area = (length + arb(0, length_change)) / 2
    bounds = {"r": r, "normalization_slope": slope, "speed_error_L2_upper": error,
              "approximate_boundary_length": length, "length_change_upper": length_change,
              "area": area}
    result = {"inputs_sha256": hashes, "degree": degree, "samples": samples, "panels": panels,
              "bounds": {name: record(value) for name, value in bounds.items()}}
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    (output / f"{case}_area.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Area: {area.str(30)}")
    return result


if __name__ == "__main__":
    run()
