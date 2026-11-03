"""Fit and certify one MFS field at a time, reusing the fitting inverse.

Only the source geometry, approximate inverse and Fourier-tail weights survive
between inputs. Fourier kernels are constructed for one boundary at a time.
The solve chooses trial coefficients; the explicit appendix formulas certify
the resulting frozen field independently of the accuracy of that solve.
"""

import numpy as np
from flint import acb, acb_mat, arb, arb_mat

from . import fourier
from .arithmetic import norm, upper
from .mfs import mfs_from_data, source_fourier_factors


class MFSFitter:
    """Reuse one approximate inverse for successive vector-valued inputs.

    There are 2*fit_degree+1 sources in each cap. Interpolation uses the real
    orthonormal Fourier coefficients through fit_degree. The unknowns are the
    constant and all but the final charge; that charge is their negative sum.
    Each call to fit stores only its own charges and Fourier coefficients.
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
        self.inverse = matrix.solve(identity, algorithm="approx").mid()
        del matrix, identity
        self.tail_weights = self._tail_weights()

    def _kernels(self, k, N):
        """Positive Fourier modes from prop:mfs-fourier-coefficients.

        Column zero multiplies the constant; the other columns multiply the
        individual charges. Both t and R_c0 t are evaluated directly, with no
        high-mode approximation and no subtraction of nearly equal fields.
        """
        trace, remainder = acb_mat(N+1, self.count+1), acb_mat(N+1, self.count+1)
        scale = 1/(4*arb.pi())
        trace[0, 0] = 1
        for l in range(self.count):
            trace[0, l+1] = -scale*self.logarithms[k, l]
            outside = self.caps[l] != k
            if outside:
                remainder[0, l+1] = -2*scale
            power = acb(1)
            for n in range(1, N+1):
                power *= self.q[k, l]
                trace[n, l+1] = scale*power/n
                if outside:
                    remainder[n, l+1] = -2*scale*power
        return trace, remainder

    def _fit_matrix(self):
        """Real orthonormal coefficients, imposing the final-charge constraint."""
        matrix = arb_mat(self.count, self.count)
        root_pi = arb.pi().sqrt()
        for k in range(self.b):
            trace, _ = self._kernels(k, self.fit_degree)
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

    def fit(self, Q):
        """Return (field, mfs) for one input Q, shaped (circle, mode, component).

        The complete inverse is applied to this input's right-hand sides.
        Constants and free charges are frozen at their exact dyadic midpoints.
        All Fourier modes through N are then enclosed by interval arithmetic.
        """
        M, dimension = fourier.degree(Q), Q.shape[2]
        assert M <= self.N
        rhs = arb_mat(self.count, dimension)
        root_pi = arb.pi().sqrt()
        for k in range(self.b):
            row = k*(2*self.fit_degree+1)
            for j in range(dimension):
                rhs[row, j] = (2*arb.pi()).sqrt()*Q[k, M, j].real
                for n in range(1, min(M, self.fit_degree)+1):
                    rhs[row+2*n-1, j] = 2*root_pi*Q[k, M+n, j].real
                    rhs[row+2*n, j] = -2*root_pi*Q[k, M+n, j].imag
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
        charges = acb_mat(coefficients)
        shape = (self.b, 2*self.N+1, dimension)
        t, Rt = np.empty(shape, dtype=object), np.empty(shape, dtype=object)
        for k in range(self.b):
            trace, remainder = self._kernels(k, self.N)
            for polynomial, values in ((t, trace*charges), (Rt, remainder*charges)):
                for n in range(self.N+1):
                    for j in range(dimension):
                        value = values[n, j]
                        polynomial[k, self.N+n, j] = value
                        polynomial[k, self.N-n, j] = value.conjugate()
        return field, {"Pi_N_t": t, "Pi_N_Rt": Rt, "q": self.q, "caps": self.caps}

    def _tail_weights(self):
        """Source-dependent factors in prop:I-Pi-t-bound, computed once."""
        trace, remainder = arb_mat(self.b, self.count), arb_mat(self.b, self.count)
        m, root_pi = self.N+1, arb.pi().sqrt()
        for k in range(self.b):
            for l in range(self.count):
                rho = self.q[k, l].abs_upper()
                z, power = rho*rho, rho**m
                trace[k, l] = upper(power/(2*root_pi*m*(1-z).sqrt()))
                if self.caps[l] != k:
                    series = (1+m*m)/(1-z)+2*m*z/(1-z)**2+z*(1+z)/(1-z)**3
                    remainder[k, l] = upper(power*series.sqrt()/root_pi)
        return trace, remainder

    def tail_bounds(self, field):
        """prop:I-Pi-t-bound, using nonnegative charge norms and source weights.

        The two matrix products are exactly the source sums in the proposition;
        taking their Euclidean norms combines the boundary components.
        """
        strengths = arb_mat(self.count, 1, [norm(a) for a in field["a"]])
        return {name: norm((matrix*strengths).entries())
                for name, matrix in zip(("t_tail_L2", "Rt_tail_H1"), self.tail_weights)}
