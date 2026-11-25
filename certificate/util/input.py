"""Load the exact decimal candidate shared by the certificates."""

import json
from hashlib import sha256
from pathlib import Path

from .arithmetic import arb_array
from . import fourier
from .geometry import candidate_geometry


FOLDER = Path(__file__).resolve().parents[1]


def load_settings(case):
    return json.loads((FOLDER / f"input_data/{case}_hyperparameters.json").read_text())


def input_hashes(case):
    """Identify the exact input files used for a certificate run."""
    return {name: sha256((FOLDER / f"input_data/{case}_{name}.json").read_bytes()).hexdigest()
            for name in ("candidate", "hyperparameters", "mfs")}


def load_candidate_coefficients(path):
    """Load c0 and the coefficients of P in the real orthonormal basis."""
    data = json.loads(Path(path).read_text())
    c0 = candidate_geometry(arb_array(data["points"]), arb_array(data["r"]),
                            arb_array(data["frames"]))
    coefficients = arb_array(data["coefficients"])
    assert coefficients.ndim == 3
    assert coefficients.shape[0] == len(c0["r"]) and coefficients.shape[2] == 3
    return c0, coefficients


def load_candidate(path):
    """Load c0 and P from the candidate's exact decimal seeds."""
    c0, coefficients = load_candidate_coefficients(path)
    return c0, fourier.from_real_coefficients(coefficients)


def read_result(path, hashes):
    result = json.loads(path.read_text())
    if result["inputs_sha256"] != hashes:
        raise ValueError(f"{path.name} does not match the current inputs.")
    return result


def fixed_point_result(case, hashes):
    """Read the verified local or published existence certificate."""
    name = f"{case}_fixed_point_bounds.json"
    path = FOLDER / "results" / name
    if not path.is_file():
        path = FOLDER / "example_output" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Run python certificate/certify.py first.")
    result = read_result(path, hashes)
    if result["fixed_point_inequalities_pass"] is not True:
        raise ValueError("The fixed-point certificate must verify existence for the current inputs.")
    return result
