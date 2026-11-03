"""Check contraction using the three bounds freshly written by certify.py."""

import json

from flint import arb, ctx

from certificate.util.arithmetic import record, upper
from certificate.util.input import FOLDER, input_hashes, load_settings


def bound(filename, name):
    """Read a rigorous upper endpoint, rather than its rounded display."""
    result = json.loads((FOLDER / "results" / filename).read_text())
    mantissa, exponent = result["bounds"][name]["upper_dyadic"]
    return arb((int(mantissa), exponent))


def contraction_bounds(epsilon, q, r, K):
    """For x -> -L^-1(F(0)+N(x)), K already includes r; there is no 1/2."""
    return {"contraction_factor": upper(q*K),
            "image_radius": upper(q*(epsilon+K*r))}


def run_certificate(case):
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    r = arb(settings["nonlinear"]["r"])
    epsilon = bound(f"{case}_bounds.json", "epsilon")
    q = bound(f"{case}_linear_bounds.json", "q")
    K = bound(f"{case}_nonlinear_bounds.json", "K")
    bounds = contraction_bounds(epsilon, q, r, K)
    bounds.update(epsilon=epsilon, q=q, r=r, K=K,
                  image_radius_over_r=upper(bounds["image_radius"]/r))

    print("qK =", bounds["contraction_factor"].str(16))
    print("(q*epsilon + q*K*r)/r =", bounds["image_radius_over_r"].str(16))
    assert bounds["contraction_factor"] < 1
    assert bounds["image_radius"] <= r
    result = {"settings": settings, "inputs_sha256": input_hashes(case),
              "bounds": {name: record(value) for name, value in bounds.items()},
              "fixed_point_inequalities_pass": True}
    (FOLDER / f"results/{case}_fixed_point_bounds.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print("Contraction certified.")
    return result
