"""Check the streamed high-mode bound against explicit real matrices."""

import numpy as np
from flint import arb, ctx

from certificate.bounds.linear import HighColumnNorms
from certificate.util.fourier import from_real_coefficients


def test_high_mode_bound_uses_real_basis_and_all_column_errors():
    # B* = [[3,-1,0], [0,2,0], [4,0,1]] in three distinct high-mode rows.
    with ctx.workprec(160):
        columns = HighColumnNorms(1)
        for values, error, degree in zip(((3, 0, 4), (-1, 2, 0), (0, 0, 1)),
                                         (3, 4, 12), (3, 2, 3)):
            real = np.full((2, 2*degree+1, 2), arb(0), dtype=object)
            real[:, :3] = arb(1000)  # Modes zero and one are projected out.
            real[0, 3, 0] = arb(values[0])  # cos(2 theta)
            real[0, 4, 1] = arb(values[1])  # sin(2 theta)
            if degree == 3:
                real[1, 6, 0] = arb(values[2])  # sin(3 theta)
            columns.add(from_real_coefficients(real), arb(error))
        bounds = columns.bounds()
        expected = {"B_tilde_norm_1": arb(5), "B_tilde_norm_infinity": arb(7),
                    "B_tilde_bound": arb(35).sqrt(), "B_error": arb(13),
                    "B_bound": arb(35).sqrt()+13}
        for name, value in expected.items():
            assert abs(bounds[name]-value) < arb("1e-40")
        matrix = np.array([[3, -1, 0], [0, 2, 0], [4, 0, 1]])
        assert np.linalg.norm(matrix, 2) < float(bounds["B_tilde_bound"])


def test_column_error_survives_projection_of_every_mode():
    with ctx.workprec(160):
        columns = HighColumnNorms(1)
        for error, degree in ((3, 0), (4, 1)):
            real = np.full((1, 2*degree+1, 2), arb(1000), dtype=object)
            columns.add(from_real_coefficients(real), arb(error))
        bounds = columns.bounds()
        assert bounds["B_tilde_bound"] == 0
        assert bounds["B_error"] == 5
        assert bounds["B_bound"] == 5
