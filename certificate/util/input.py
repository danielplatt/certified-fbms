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


def load_candidate(path):
    """Load c0 and P from the candidate's exact decimal seeds."""
    data = json.loads(Path(path).read_text())
    c0 = candidate_geometry(arb_array(data["points"]), arb_array(data["r"]),
                            arb_array(data["frames"]))
    P = fourier.from_real_coefficients(arb_array(data["coefficients"]))
    assert P.shape[0] == len(c0["r"]) and P.shape[2] == 3
    return c0, P
