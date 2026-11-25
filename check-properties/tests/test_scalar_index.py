"""Check the scalar DtN assembly and the verified fifth-eigenvalue bound."""

from pathlib import Path
import sys

import numpy as np
from flint import arb, ctx

from certificate.util.arithmetic import arb_array, norm
from certificate.util.geometry import candidate_geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from util.scalar_dtn import scalar_dtn_matrix
from util.spectral_eigenvalue import fifth_eigenvalue


def test_scalar_dtn_on_two_antipodal_caps():
    with ctx.workprec(160):
        radii = arb_array(["0.5", "0.6"])
        c0 = candidate_geometry(
            arb_array([["0", "0", "1"], ["0", "0", "-1"]]), radii,
            arb_array([[["1", "0", "0"], ["0", "1", "0"]],
                       [["1", "0", "0"], ["0", "-1", "0"]]]))
        # In log(tan(r/2)) coordinates the domain is a cylinder. Its ends
        # admit disjoint collars of width 1/2, giving C_0 = 2.
        length = -((radii[0] / 2).tan() * (radii[1] / 2).tan()).log()
        assert length > 1
        matrix, epsilon, errors = scalar_dtn_matrix(c0, 2, arb(2), batch_size=3)

        # Circle-major orthonormal basis: constant, cos(1), sin(1), cos(2), sin(2).
        exact = np.full((10, 10), arb(0), dtype=object)
        for j, n in enumerate((0, 1, 1, 2, 2)):
            diagonal = 1 / length if n == 0 else n * (n * length).coth()
            coupling = -1 / length if n == 0 else -n / (n * length).sinh()
            # At the south pole the angular frame reverses the longitude.
            if j in (2, 4):
                coupling = -coupling
            exact[j, j] = exact[j + 5, j + 5] = diagonal
            exact[j, j + 5] = exact[j + 5, j] = coupling

        assert len(errors) == 10
        assert epsilon >= 2 * norm(errors)
        # The Frobenius norm tests every entry; the upper threshold is the
        # smallest nonzero coupling, so even the mode-two signs are resolved.
        assert norm(exact - matrix) < epsilon < 2 / (2 * length).sinh()


def test_fifth_eigenvalue_includes_matrix_uncertainty(tmp_path, monkeypatch):
    monkeypatch.setattr("util.spectral_eigenvalue.shutil.which", lambda _: None)
    with ctx.workprec(160):
        matrix = np.full((6, 6), arb(0), dtype=object)
        for i, value in enumerate((-4, -3, -2, -1, 1, 1)):
            matrix[i, i] = arb(value)
        matrix[4, 5] = matrix[5, 4] = arb(0, 0.125)
        _, bounds = fifth_eigenvalue(matrix, enclosure_path=tmp_path / "matrix.mat")
        # The corner with both off-diagonals equal to 1/8 attains 7/8.
        assert arb("0.874999") < bounds["fifth_eigenvalue_lower"] <= arb("0.875")
