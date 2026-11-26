"""Outward transfer of the finite matrix to MATLAB/INTLAB."""

from pathlib import Path
import subprocess

from scipy.io import loadmat, savemat

from certificate.util.arithmetic import binary64_enclosure


ROOT = Path(__file__).resolve().parents[2]


def inverse_A_bound(A, case):
    """Certify the inverse norm and largest eigenvalue with INTLAB.

    The .mat files retain the full interval input and the exact binary64
    symmetric approximate inverse in certificate/results/linear/<case>.

    Args:
        A: Square symmetric array of Arb entries enclosing the finite matrix.
        case: Case identifier, such as "b61", used to select the output folder.

    Returns:
        A dictionary containing dimension and scalar bounds for the inverse
        norm, largest inverse eigenvalue and verification diagnostics.
        Returned floats are exact dyadic endpoints; names ending in "lower"
        denote lower bounds, all other bounds are upper endpoints.
    """
    print("Certifying the inverse with INTLAB", flush=True)
    folder = (ROOT / f"certificate/results/linear/{case}").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    input_path, output_path = folder / "A_enclosure.mat", folder / "A_inverse.mat"
    low, high = binary64_enclosure(A)
    savemat(input_path, {"A_lo": low, "A_hi": high})
    bounds_path = ROOT / "certificate/bounds"
    quoted = [str(path).replace("'", "''")
              for path in (bounds_path, input_path, output_path)]
    command = f"addpath('{quoted[0]}'); inverse_A('{quoted[1]}','{quoted[2]}');"
    subprocess.run(["matlab", "-nojvm", "-sd", str(ROOT), "-batch", command],
                   cwd=ROOT, check=True)
    result = loadmat(output_path)
    names = ("norm_J", "defect", "A_inverse_bound", "min_singular_lower",
             "J_max_eigenvalue_lower", "J_max_eigenvalue_upper",
             "A_inverse_error_bound", "A_inverse_max_eigenvalue_lower",
             "A_inverse_max_eigenvalue_upper")
    return {**{name: result[name].item() for name in names},
            "dimension": int(result["dimension"].item())}
