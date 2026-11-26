"""Fit and certify one MFS field at a time, reusing the fitting inverse.

Only the source geometry, approximate inverse and Fourier-tail weights survive
between inputs. Fourier kernels are constructed for one boundary at a time.
The solve chooses trial coefficients. The formulas in prop:mfs-fourier-coefficients
and prop:mfs-truncation-bounds certify the resulting frozen field independently
of the accuracy of that solve.
"""

import numpy as np
from flint import arb, arb_mat

from . import fourier
from .mfs import (evaluate_mfs, fourier_kernels, mfs_from_data,
                  source_fourier_factors, tail_bounds, tail_weights)


class MFSFitter:
    """Construct MFS fields approximating vector-valued Fourier boundary data.
    fit(phi) returns a field with zero total charge and rigorous Fourier
    enclosures of its boundary trace and DtN difference through mode N.
    tail_bounds(field) bounds the L2 trace tail and H1 DtN difference tail
    beyond N. No comparison between the input phi and the fitted field takes
    place here.

    The source geometry, approximate fitting inverse and precomputed tail
    weights are reused across inputs.

    The approximating field is produced using Fourier coefficient interpolation.
    No theoretical guarantees of interpolation are used and other implementation
    choices are possible.

    Args:
        c0: Configuration dictionary from candidate_geometry. The Arb arrays
            p, e1 and e2 have shape (b, 3): unit cap centres and orthonormal
            tangent frames. Angular radii r have shape (b,), in radians.
        fit_degree: Positive integer cutoff for the Fourier coefficients
            used in interpolation; also sets 2*fit_degree+1 sources per cap.
        fit_ratio: Scalar convertible to Arb, strictly between zero and one.
            Source circles are chosen at angular distance
            2*atan(fit_ratio*tan(r_k/2)) from each cap centre p_k.
        N: Non-negative integer Fourier cutoff for the certified MFS trace,
            DtN difference and tail bounds. Inputs passed to fit must have
            Fourier degree at most N.
    """

    def __init__(self, c0, fit_degree, fit_ratio, N):
        assert fit_degree >= 1 and N >= 0
        ratio = arb(fit_ratio)
        assert 0 < ratio < 1
        self.b, self.fit_degree, self.N = len(c0["r"]), fit_degree, N
        self.source_seeds = []
        for k, r in enumerate(c0["r"]):
            radius = ratio*(r/2).tan()
            for l in range(2*fit_degree+1):
                theta = 2*arb.pi()*l/(2*fit_degree+1)
                seed = ((1-radius**2)*c0["p"][k]
                        +2*radius*(theta.cos()*c0["e1"][k]
                                    +theta.sin()*c0["e2"][k]))/(1+radius**2)
                self.source_seeds.append([x.mid().str(80, radius=False) for x in seed])
        self.count = len(self.source_seeds)
        self.sources = mfs_from_data({
            "source_seeds": self.source_seeds, "constant": ["0"],
            "free_charges": [["0"]]*(self.count-1),
        })["s"]
        self.q, self.logarithms, self.caps = source_fourier_factors(c0, self.sources)
        matrix = self._fit_matrix()
        identity = arb_mat(self.count, self.count)
        for l in range(self.count):
            identity[l, l] = 1

        # Approximately maps target Fourier coefficients to MFS coefficients.
        self.inverse = matrix.solve(identity, algorithm="approx").mid()
        del matrix, identity
        self.tail_weights = tail_weights(self.q, self.caps, self.N)

    def _fit_matrix(self):
        """Real orthonormal coefficients, imposing the final-charge constraint."""
        matrix = arb_mat(self.count, self.count)
        root_pi = arb.pi().sqrt()
        for k in range(self.b):
            trace, _ = fourier_kernels(self.q[k], self.logarithms[k],
                                       self.caps != k, self.fit_degree)
            # complex-to-real Fourier coefficient conversion
            for n in range(self.fit_degree+1):
                rows = [(0, (2*arb.pi()).sqrt(), False)] if n == 0 else [
                    (2*n-1, 2*root_pi, False), (2*n, -2*root_pi, True),
                ]
                for local, scale, imaginary in rows:
                    row = k*(2*self.fit_degree+1)+local
                    part = (lambda z: z.imag) if imaginary else (lambda z: z.real)
                    matrix[row, 0] = scale*part(trace[n, 0])
                    for l in range(self.count-1):
                        matrix[row, l+1] = scale*part(trace[n, l+1]-trace[n, self.count])
        return matrix

    def fit(self, phi):
        """Return (field, mfs) for one input phi, shaped (circle, mode, component).

        The complete inverse is applied to this input's right-hand sides.
        Constants and free charges are frozen at their exact dyadic midpoints.
        All Fourier modes through N are then enclosed by interval arithmetic.
        """
        M, dimension = fourier.degree(phi), phi.shape[2]
        assert M <= self.N
        rhs = arb_mat(self.count, dimension)
        root_pi = arb.pi().sqrt()
        # complex-to-real Fourier coefficient conversion
        for k in range(self.b):
            row = k*(2*self.fit_degree+1)
            for j in range(dimension):
                rhs[row, j] = (2*arb.pi()).sqrt()*phi[k, M, j].real
                for n in range(1, min(M, self.fit_degree)+1):
                    rhs[row+2*n-1, j] = 2*root_pi*phi[k, M+n, j].real
                    rhs[row+2*n, j] = -2*root_pi*phi[k, M+n, j].imag
        solution = self.inverse*rhs
        coefficients = arb_mat(self.count+1, dimension)
        for j in range(dimension):
            for l in range(self.count):
                coefficients[l, j] = solution[l, j].mid()
            coefficients[self.count, j] = -sum(
                (coefficients[l, j] for l in range(1, self.count)), arb(0))
        field = {
            "s": self.sources,
            "a0": np.array([coefficients[0, j] for j in range(dimension)], dtype=object),
            "a": np.array([[coefficients[l+1, j] for j in range(dimension)]
                           for l in range(self.count)], dtype=object),
        }
        return field, evaluate_mfs(field, self.q, self.logarithms, self.caps, self.N)

    def tail_bounds(self, field):
        """prop:mfs-truncation-bounds, reusing the source weights."""
        return tail_bounds(field, self.tail_weights)
