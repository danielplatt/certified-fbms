"""Certify A, B, C, the Schur complement, and the a priori estimate.

One DtN input is fitted, certified, and used in A and B before proceeding to
the next. The fitting inverse and local Fourier pairing matrices are reused;
the DtN fields and the rectangular high-mode matrix are never retained.
"""

import json

import numpy as np
from flint import acb, arb, arb_mat, ctx

from certificate.util import appendix_bounds as appendix
from certificate.util import fourier
from certificate.util.arithmetic import norm, record, upper
from certificate.util.boundary import boundary_bounds
from certificate.util.fit_mfs import MFSFitter
from certificate.util.frame import frame_approximation, basis_errors
from certificate.util.geometry import scaled_configuration_velocities
from certificate.util.input import FOLDER, input_hashes, load_candidate, load_settings
from certificate.util.mfs import load_mfs, mfs_fourier_coefficients


def _sup(f):
    return max(fourier.coefficient_l1(f))


def _project_frame(G, f):
    """The complete Fourier polynomial G^T f, without truncating products."""
    return np.stack([fourier.dot(G[:, :, :, a], f) for a in range(2)], axis=2)


def real_coefficients(f, degree):
    """Convert one circle's complex Fourier coefficients to the real basis.

    Args:
        f: NumPy object array of Acb coefficients, shape
            (1, 2*M+1, dimension), in signed modes -M,...,M. Must enclose
            conjugate-symmetric coefficients of a real-valued polynomial.
        degree: Non-negative integer cutoff. Higher modes are discarded;
            missing modes are padded with zero.

    Returns:
        An arb_mat column of shape (dimension*(2*degree+1), 1). Each vector
        component contributes a consecutive block ordered constant, cosine 1,
        sine 1, ..., cosine degree, sine degree, in the orthonormal basis
        1/sqrt(2*pi), cos(n*theta)/sqrt(pi), sin(n*theta)/sqrt(pi).
        No bound for the discarded modes is returned.
    """
    f = fourier.pad(f, degree) if fourier.degree(f) < degree else fourier.truncate(f, degree)
    values = []
    root_pi = arb.pi().sqrt()
    for a in range(f.shape[2]):
        values.append((2*arb.pi()).sqrt()*f[0, degree, a].real)
        for n in range(1, degree+1):
            values.extend((2*root_pi*f[0, degree+n, a].real,
                           -2*root_pi*f[0, degree+n, a].imag))
    return arb_mat([[v] for v in values])


def local_basis(N):
    """Represent the scalar real orthonormal basis by complex Fourier coefficients.

    Args:
        N: Non-negative integer maximum frequency.

    Returns:
        Tuple (values, labels), two lists of length 2*N+1, ordered constant,
        cosine 1, sine 1, ..., cosine N, sine N.
        values: NumPy object arrays of Acb coefficients representing
            1/sqrt(2*pi), cos(n*theta)/sqrt(pi), sin(n*theta)/sqrt(pi).
            Each frequency-n element has shape (1, 2*n+1), for one circle
            and signed modes -n,...,n; these are coefficients, not samples.
        labels: Corresponding tuples (n, kind), where kind is "constant",
            "cos" or "sin". The constant has label (0, "constant").
    """
    values, labels = [], []
    for n in range(N+1):
        for kind in (("constant",) if n == 0 else ("cos", "sin")):
            f = np.full((1, 2*n+1), acb(0), dtype=object)
            if n == 0:
                f[0, 0] = 1/(2*arb.pi()).sqrt()
            else:
                f[0, 2*n] = (acb(1) if kind == "cos" else acb(0, -1))/(2*arb.pi().sqrt())
                f[0, 0] = f[0, 2*n].conjugate()
            values.append(f)
            labels.append((n, kind))
    return values, labels


class Assembly:
    """For the linearisation blocks, enclose A and produce B* columns.

    Fourier indices run through circle, frame column, constant/cos1/sin1/...
    before the free configuration coordinates and the three rotations.
    Within each circle, the manuscript instead orders by scalar basis
    element and then frame column; see eqn:Fourier-basis.
    One triangle of A is enclosed and reflected by exact Hessian symmetry.
    Finite pairings use quadrature-enclosed coefficients of Gamma; G is
    used only for DtN input approximations and the polynomial B* columns.

    Args:
        P: Acb Fourier array of shape (b, 2*M+1, 3), in signed modes
            -M,...,M, representing a real-valued polynomial. Defines
            gamma0=P/|P| and its tangent frame Gamma.
        base: Dictionary from dtn_approximation for gamma0, containing
            h_tilde, an Acb array of shape (b, 2*H+1, 3) for a degree-H
            approximation to Lambda_c0 gamma0, and error_H1, a scalar Arb
            upper bound for its global H1 error.
        normalization: Dictionary from normalization_errors(P), supplying
            gamma0_minus_P_derivative_L2, an Arb array of shape (3,) with
            global L2 error bounds for derivative orders 0,1,2.
        frame: Dictionary from frame_approximation(P, ...). G is an Acb
            array of shape (b, 2*F+1, 3, 2) for a degree-F approximation
            to Gamma. coefficients has shape (b, 2*L+1, 3, 2) and encloses
            the exact Gamma coefficients through degree L. derivative_L2
            is an Arb array of shape (b, 3), bounding the L2 errors in
            Gamma-G and its first two derivatives on each circle.
            L must be at least N modes beyond both dtn_N and every gminus
            degree; this is checked below.
        free: Ordered sequence of distinct zero-based configuration indices.
            For circle k, 3*k and 3*k+1 select the two centre coordinates;
            3*k+2 selects displacement in log(tan(r_k/2)).
        c0: Configuration dictionary from candidate_geometry, with Arb
            arrays p, e1, e2 of shape (b, 3) and radii r of shape (b,).
        C_1: Scalar Arb upper bound for
            ||Lambda_c0-Lambda_dec||_(L2->H1), from collar_bound.
        omega: Positive scalar convertible to Arb; the certified collar
            width at c0 in the coordinate log(tan(r/2)).
        N: Non-negative integer cutoff for the low Fourier modes in A;
            includes both frame components and frequencies through N.
        dtn_N: Non-negative integer upper bound on the Fourier degrees of
            the DtN polynomials subsequently supplied to consume. Used to
            determine the coverage needed for finite pairings.

    Attributes:
        nf: Number of Fourier basis columns, 2*b*(2*N+1), accounting for
            both frame components on each circle. Their indices are 0,...,nf-1.
        nm: Number of free configuration columns, len(free). Their indices
            are nf,...,nf+nm-1, in the order of free.

    The remaining three columns are rotations; their B* approximations
    are produced separately by rotation_columns.
    """

    def __init__(self, P, base, normalization, frame, free, c0, C_1, omega, N, dtn_N):
        """Allocate A and prepare the geometry, polynomials and bounds.

        Args:
            P, base, normalization, frame, free, c0, C_1, omega, N, dtn_N:
                Constructor inputs described in the Assembly class docstring.

        Returns:
            None. Initialises the instance data used by the other methods.
        """
        # Set up the basis indices and allocate the finite matrix A.
        self.base, self.frame = base, frame
        self.C_1, self.omega = C_1, arb(omega)
        self.b, self.nm = len(P), len(free)
        self.scalars, self.mode_labels = local_basis(N)
        self.modes = len(self.scalars)
        self.labels = [(k, a, m) for k in range(self.b) for a in range(2)
                       for m in range(self.modes)]
        self.nf = len(self.labels)
        self.A = np.full((self.nf+self.nm+3,)*2, arb(0), dtype=object)

        # Compute scaled configuration velocities and their parameter derivatives.
        (self.alpha_tilde, self.beta_tilde,
         self.d_alpha_tilde, self.d_beta_tilde) = scaled_configuration_velocities(c0, free)
        self.circles = [raw//3 for raw in free]

        # Form boundary polynomials shared by the linearisation blocks.
        self.P_prime = fourier.differentiate(P)
        h_tilde = base["h_tilde"]
        self.potential = fourier.dot(P, h_tilde)
        self.stress = fourier.add(fourier.dot(self.P_prime, self.P_prime), -fourier.dot(h_tilde, h_tilde))
        self.mixed = fourier.dot(self.P_prime, h_tilde)

        # Prepare configuration polynomials and velocity sup-norm bounds.
        # gplus supplies the DtN inputs; gminus supplies the derivative terms.
        self.gplus, self.gminus = [], []
        self.velocity, self.velocity_prime, self.a_sup, self.b_sup = [], [], [], []
        for j, k in enumerate(self.circles):
            a, b = self.alpha_tilde[j, k:k+1], self.beta_tilde[j, k:k+1]
            self.gplus.append(fourier.add(fourier.scalar_times(a, h_tilde[k:k+1]),
                                         fourier.scalar_times(b, self.P_prime[k:k+1])))
            self.gminus.append(fourier.add(fourier.scalar_times(a, self.P_prime[k:k+1]),
                                          -fourier.scalar_times(b, h_tilde[k:k+1])))
            self.a_sup.append(_sup(a))
            self.b_sup.append(_sup(b))
            self.velocity.append(norm([_sup(a), _sup(b)]))
            self.velocity_prime.append(norm([_sup(fourier.differentiate(a)),
                                             _sup(fourier.differentiate(b))]))
        self.gplus_norms = [fourier.Hs_norm(g) for g in self.gplus]

        # Collect norms and errors for the base boundary data and its DtN output.
        self.errors = normalization["gamma0_minus_P_derivative_L2"]
        self.pair_error = norm([self.errors[1], self.errors[2], base["error_H1"]])
        self.pair = norm([fourier.Hs_norm(self.P_prime, 1), fourier.Hs_norm(h_tilde, 1)])
        self.h_tilde_sup = _sup(h_tilde)

        # Bound the frame approximation error, alone and on each basis input.
        self.frame_error = norm(frame["derivative_L2"][:, 0])
        self.frame_errors = [basis_errors(frame, k, self.mode_labels[m][0])
                             for k, a, m in self.labels]

        # Prepare finite pairings with Gamma and the potential term.
        self.pairing_degree = max(dtn_N, max(map(fourier.degree, self.gminus), default=0))
        assert fourier.degree(frame["coefficients"]) >= self.pairing_degree+N
        self.pairing_matrices = []
        self.potential_matrices = []
        self.product_norms = [[fourier.Hs_norm(fourier.product(s, t))
                               for t in self.scalars] for s in self.scalars]
        print("Preparing local Fourier pairing matrices", flush=True)
        for k in range(self.b):
            vectors = []
            for a in range(2):
                for s in self.scalars:
                    f = fourier.scalar_times(s, frame["coefficients"][k:k+1, :, :, a])
                    vectors.append(real_coefficients(f, self.pairing_degree))
            self.pairing_matrices.append(arb_mat([
                [v[row, 0] for row in range(v.nrows())] for v in vectors]))
            self.potential_matrices.append([
                [fourier.inner_product(self.potential[k:k+1], fourier.product(s, t))
                 for t in self.scalars] for s in self.scalars])

        # Precompute local derivative terms in the Fourier/configuration block.
        self.fm_first = []
        for k, g in zip(self.circles, self.gminus):
            # Integration by parts leaves a finite pairing with exact Gamma.
            self.fm_first.append(-self.pairing_matrices[k]*real_coefficients(
                fourier.differentiate(g), self.pairing_degree))

        # Record the largest H2 input error and initialise running DtN errors.
        self.max_frame_error = max(upper(norm([e[0], arb(2).sqrt()*e[1], e[2]]))
                                   for e in self.frame_errors)
        self.max_fourier_error, self.max_moduli_error = arb(0), arb(0)

    def target(self, i):
        """Return the polynomial DtN input selected by column index i.

        For a Fourier column (i < self.nf), return G phi_i.
        For a configuration column, set j=i-self.nf and return
        alpha_tilde_j*h_tilde+beta_tilde_j*P', using the base h_tilde.

        Args:
            i: Zero-based integer with 0 <= i < self.nf+self.nm. Fourier
                columns come first, followed by configuration columns in
                the order of free; rotation columns are excluded.

        Returns:
            An Acb Fourier array of shape (self.b, 2*M+1, 3), where M is
            the returned polynomial's degree. Modes are ordered -M,...,M;
            coefficients vanish outside the selected boundary circle.
        """
        if i < self.nf:
            k, a, m = self.labels[i]
            local = fourier.scalar_times(self.scalars[m], self.frame["G"][k:k+1, :, :, a])
        else:
            j = i-self.nf
            k, local = self.circles[j], self.gplus[j]
        result = np.full((self.b, local.shape[1], 3), acb(0), dtype=object)
        result[k:k+1] = local
        return result

    def input_error(self, i):
        """Bound the H2 error of target(i) as an input to the DtN estimate.

        Args:
            i: Zero-based column index with 0 <= i < self.nf+self.nm,
                using the same ordering as target.

        Returns:
            A scalar Arb upper bound for ||Gamma phi_i-target(i)||_H2
            for Fourier columns. For configuration columns, returns zero:
            the DtN input certified at this step is target(i) itself.
            Errors from replacing the exact configuration data by this
            polynomial are accounted for in consume.

        See prop:DtN-error.
        """
        if i >= self.nf:
            return arb(0)
        e = self.frame_errors[i]
        return norm([e[0], arb(2).sqrt()*e[1], e[2]])

    def consume(self, i, column):
        """Update entries of A and return a polynomial approximation for B*.

        Updates symmetric entries of self.A and the running DtN error maxima.

        Args:
            i: Zero-based column index with 0 <= i < self.nf+self.nm,
                using the same ordering as target.
            column: Dictionary from dtn_approximation using target(i) and
                input_error(i). h_tilde is an Acb Fourier array of shape
                (self.b, 2*H+1, 3), in modes -H,...,H, with H <= dtn_N.
                error_H1 is a scalar Arb upper bound for the H1 error in
                approximating Lambda_c0(Gamma phi_i) for Fourier columns,
                or Lambda_c0(target(i)) for configuration columns.

        Returns:
            Tuple (polynomial, error). polynomial is an Acb Fourier array
            of shape (self.b, 2*M+1, 2), in modes -M,...,M, retaining the
            full degree M of the products. error is a scalar Arb upper
            bound for the L2 difference between the i-th B* column and
            (Id-Pi_N)polynomial. The caller applies this high-mode projection.

        See eqn:Fourier-Fourier-approximation, eqn:Fourier-Fourier-error,
        lem:configuration-linearisation, eqn:B-Fourier-columns and eqn:B-moduli-columns.
        """
        # This column's DtN approximation and its H1 error.
        h_tilde, error = column["h_tilde"], column["error_H1"]
        G = self.frame["G"]
        if i < self.nf:
            # Fourier column.
            self.max_fourier_error = max(self.max_fourier_error, error)
            k, a, m = self.labels[i]

            # A: Fourier/Fourier entries; enclose the upper triangle and reflect.
            for l in range(self.b):
                pairings = self.pairing_matrices[l]*real_coefficients(h_tilde[l:l+1], self.pairing_degree)
                for component in range(2):
                    for mode in range(self.modes):
                        j = (2*l+component)*self.modes+mode
                        if j < i:
                            continue
                        central, entry_error = pairings[component*self.modes+mode, 0], error
                        if l == k and component == a:
                            central -= self.potential_matrices[k][m][mode]
                            entry_error += self.product_norms[m][mode]*(
                                self.base["error_H1"]+self.h_tilde_sup*self.errors[0])
                        self.A[i, j] = self.A[j, i] = arb(central, upper(entry_error))

            # A: Fourier/configuration entries and their symmetric counterparts.
            local_phi = self.target(i)[k:k+1]
            phi_prime_norm = fourier.Hs_norm(fourier.differentiate(local_phi))+self.frame_errors[i][1]
            h_tilde_norm = fourier.Hs_norm(h_tilde)
            for j, l in enumerate(self.circles):
                central = -fourier.inner_product(h_tilde[l:l+1], self.gplus[j])
                if l == k:
                    central += self.fm_first[j][a*self.modes+m, 0]
                av, bv = self.a_sup[j], self.b_sup[j]
                entry_error = ((av*phi_prime_norm+bv*h_tilde_norm)*self.errors[1]
                    +(bv*phi_prime_norm+av*h_tilde_norm)*self.base["error_H1"]
                    +error*(self.gplus_norms[j]+av*self.base["error_H1"]+bv*self.errors[1]))
                self.A[i, self.nf+j] = self.A[self.nf+j, i] = arb(central, upper(entry_error))

            # A: Fourier/rotation entries and their symmetric counterparts.
            for j in range(3):
                rho = self.frame["coefficients"][k:k+1, :, j, 1-a]
                value = (-1 if a == 0 else 1)*fourier.inner_product(self.scalars[m], rho)
                self.A[i, self.nf+self.nm+j] = self.A[self.nf+self.nm+j, i] = value

            # B*: Fourier column polynomial, before high-mode projection.
            polynomial = _project_frame(G, h_tilde)
            correction = fourier.product(self.potential[k:k+1], self.scalars[m])
            degree = max(fourier.degree(polynomial), fourier.degree(correction))
            polynomial = fourier.pad(polynomial, degree)
            polynomial[k:k+1, :, a] -= fourier.pad(correction, degree)

            # L2 error bound for the projected B* column.
            B_error = upper(error+_sup(h_tilde)*self.frame_error+_sup(self.scalars[m])*(
                self.base["error_H1"]+self.h_tilde_sup*self.errors[0]))
        else:
            # Configuration column.
            j = i-self.nf
            self.max_moduli_error = max(self.max_moduli_error, error)

            # A: configuration/configuration entries; upper triangle and reflection.
            for l in range(j+1):
                k = self.circles[l]
                central = fourier.inner_product(self.gplus[l], h_tilde[k:k+1])
                if k == self.circles[j]:
                    central += fourier.inner_product(self.gplus[l], fourier.differentiate(self.gminus[j]))
                da, db = self.d_alpha_tilde[l, j, k:k+1], self.d_beta_tilde[l, j, k:k+1]
                central += fourier.inner_product(da, self.stress[k:k+1])/2-fourier.inner_product(db, self.mixed[k:k+1])
                # K bounds the symmetric polarization of the quadratic form,
                # rather than its unsymmetrized integral representation.
                K = (norm([_sup(da), _sup(db)])/2+self.velocity[l]*(
                    2*self.velocity_prime[j]+(1+1/self.omega)*self.velocity[j]))
                entry_error = (K*(2*self.pair+self.pair_error)*self.pair_error
                               +self.gplus_norms[l]*error)
                self.A[self.nf+l, self.nf+j] = self.A[self.nf+j, self.nf+l] = arb(central, upper(entry_error))

            # B*: configuration column polynomial, before high-mode projection.
            local = -fourier.differentiate(self.gminus[j])
            degree = max(fourier.degree(local), fourier.degree(h_tilde))
            H = -fourier.pad(h_tilde, degree)
            k = self.circles[j]
            H[k:k+1] += fourier.pad(local, degree)
            polynomial = _project_frame(G, H)

            # L2 error bound for the projected B* column.
            B_error = upper(error+_sup(H)*self.frame_error+(2+self.C_1)*(
                self.velocity[j]+self.velocity_prime[j])*self.pair_error)
        return polynomial, B_error

    def rotation_columns(self):
        """Generate polynomial approximations for the three rotation columns of B*.

        Args:
            None.

        Returns:
            A generator yielding three (polynomial, error) pairs in coordinate
            axis order. polynomial is an Acb Fourier array of shape
            (self.b, 2*F+1, 2), where F is the degree of G, in modes -F,...,F.
            error is a scalar Arb upper bound for the L2 difference between
            the corresponding B* column and (Id-Pi_N)polynomial. The caller
            applies this high-mode projection.

        See eqn:B-rotation-columns.
        """
        G = self.frame["G"]
        for j in range(3):
            yield np.stack([-G[:, :, j, 1], G[:, :, j, 0]], axis=2), self.frame_error


class HighColumnNorms:
    """Accumulate the norm bound for B from the columns of B*.

    Use the real orthonormal Fourier basis on modes n>N. Row sums suffice;
    the rectangular matrix is never retained. Transposition exchanges the
    induced 1 and infinity norms.

    For column errors e_i with ||e_i||<=E_i, contractivity and Cauchy--Schwarz
    give ||sum_i x_i (I-Pi_N)e_i|| <= sum_i |x_i| E_i
    <= (sum_i E_i^2)^(1/2) ||x||_2. This bounds B-B_tilde; using the largest
    individual E_i alone would not bound the operator error.
    """
    def __init__(self, N):
        self.N = N
        self.row_sums = {}
        self.maximum_column_sum, self.squared_errors = arb(0), arb(0)

    def add(self, f, error):
        M = fourier.degree(f)
        column_sum = arb(0)
        for k in range(len(f)):
            for a in range(f.shape[2]):
                for n in range(self.N+1, M+1):
                    value = f[k, M+n, a]
                    # complex-to-real Fourier coefficient conversion
                    for kind, part in enumerate((value.real, value.imag)):
                        entry = upper(2*arb.pi().sqrt()*part.abs_upper())
                        row = (k, a, n, kind)
                        self.row_sums[row] = self.row_sums.get(row, arb(0))+entry
                        column_sum += entry
        self.maximum_column_sum = max(self.maximum_column_sum, upper(column_sum))
        self.squared_errors += error**2

    def bounds(self):
        maximum_row_sum = max((upper(s) for s in self.row_sums.values()), default=arb(0))
        finite = upper((self.maximum_column_sum*maximum_row_sum).sqrt())
        error = upper(self.squared_errors.sqrt())
        return {"B_tilde_norm_1": maximum_row_sum, "B_tilde_norm_infinity": self.maximum_column_sum,
                "B_tilde_bound": finite, "B_error": error, "B_bound": upper(finite+error)}


def bound_C(base, geometry, C_1, N):
    """Certify coercivity and an inverse norm bound for the high-mode block C.

    Checks that the computed coercivity bound is strictly positive.

    Args:
        base: Dictionary from dtn_approximation for gamma0, containing
            h_tilde, an Acb Fourier array of shape (b, 2*M+1, 3) in modes
            -M,...,M, and error_H1, a scalar Arb upper bound for
            ||Lambda_c0 gamma0-h_tilde||_H1.
        geometry: Dictionary from boundary_bounds for the same gamma0.
            Gamma_second_L2_max is a scalar Arb upper bound for
            max_k ||Gamma_k''||_L2, using the Frobenius norm on each circle.
        C_1: Scalar Arb upper bound for
            ||Lambda_c0-Lambda_dec||_(L2->H1), from collar_bound.
        N: Non-negative integer Fourier cutoff; C acts on modes |n| > N.

    Returns:
        A dictionary of scalar Arb endpoints:
        commutator_L2: Upper bound for the L2->L2 norm of the map
            v -> Lambda_dec(Gamma v)-Gamma Lambda_dec(v).
        potential_Linfinity: Upper bound for ||Lambda_c0 gamma0||_Linfinity.
        C_lower: Positive lower bound satisfying
            <Cv,v>_L2 >= C_lower*||v||_L2^2 on the high-mode subspace.
        C_inverse_bound: Upper bound for ||C^-1||_(L2->L2) on that subspace.

    See eqn:linearisation-C-bound and eqn:C-commutator.
    """
    c_infinity = (1/(2*arb.pi().tanh())).sqrt()
    commutator = upper((arb.pi()/6).sqrt()*geometry["Gamma_second_L2_max"])
    potential = upper(_sup(base["h_tilde"])+c_infinity*base["error_H1"])
    lower = (N+1-commutator-C_1-potential).lower()
    assert lower > 0
    return {"commutator_L2": commutator, "potential_Linfinity": potential,
            "C_lower": lower, "C_inverse_bound": upper(1/lower)}


def schur_bound(inverse, B, C_inverse):
    """Bound the inverses of the Schur complement and the full linearisation.

    Norms use L2 on boundary components and Euclidean norms on finite
    coordinates. Checks positivity of the largest eigenvalue of A^-1
    and that the computed Schur parameter is strictly below one.

    Args:
        inverse: Dictionary from inverse_A_bound, with scalar endpoints
            convertible to Arb. A_inverse_bound bounds ||A^-1||;
            A_inverse_max_eigenvalue_lower and
            A_inverse_max_eigenvalue_upper bound its largest eigenvalue.
        B: Non-negative scalar Arb upper bound for ||B||, equivalently ||B*||.
        C_inverse: Non-negative scalar Arb upper bound for ||C^-1||,
            for a strictly positive high-mode block C, as certified by bound_C.

    Returns:
        A dictionary of scalar Arb endpoints:
        schur_eta: Upper bound for
            lambda_max(A^-1)*||B||^2*||C^-1||, checked to be less than one.
        schur_margin: Positive lower bound for 1-schur_eta.
        schur_inverse_bound: Upper bound for ||(A-B C^-1 B*)^-1||.
        q0: Upper bound for the inverse norm of the full block operator
            L=[[A,B],[B*,C]] in the product L2/Euclidean norm.

    See prop:L2-inverse-bound.
    """
    positive = arb(inverse["A_inverse_max_eigenvalue_upper"])
    assert arb(inverse["A_inverse_max_eigenvalue_lower"]) > 0
    eta = upper(positive*B**2*C_inverse)
    assert eta < 1
    schur_inverse = max(arb(inverse["A_inverse_bound"]), upper(positive/(1-eta)))
    q0 = upper(C_inverse+(1+B**2*C_inverse**2)*schur_inverse)
    return {"schur_eta": eta, "schur_margin": (1-eta).lower(),
            "schur_inverse_bound": schur_inverse, "q0": q0}


def a_priori_bound(base, geometry, collar, alpha_tilde, beta_tilde):
    """Compute the a priori coefficient kappa and its supporting norm bounds.

    Args:
        base: Dictionary from dtn_approximation for gamma0, containing
            h_tilde, an Acb Fourier array of shape (b, 2*M+1, 3) in modes
            -M,...,M, and error_H1, a scalar Arb upper bound for
            ||Lambda_c0 gamma0-h_tilde||_H1.
        geometry: Dictionary from boundary_bounds for the same gamma0,
            supplying scalar Arb norm bounds Gamma_prime_Linf,
            Gamma_second_Linf, Gamma_second_L2_max, Gamma_prime_L2,
            gamma_prime_Linf and gamma_prime_H2. Frame norms use the
            Frobenius norm; L2 and H2 norms combine all circles except
            Gamma_second_L2_max, which bounds max_k ||Gamma_k''||_L2.
        collar: Dictionary from collar_bound for c0. C_1 and C_2 are scalar
            Arb upper bounds for Lambda_c0-Lambda_dec from L2 to H1 and H2,
            respectively.
        alpha_tilde, beta_tilde: Acb Fourier arrays from
            scaled_configuration_velocities, each of shape (n_free, b, 3),
            with axes (free direction, circle, mode) and modes -1,0,1.
            They enclose normal and tangential velocities divided by sin(r_k)
            at c0, in the same free-coordinate order.

    Returns:
        A dictionary of scalar Arb upper endpoints:
        h0_H1, h0_H2: Bounds for ||Lambda_c0 gamma0||_H1 and
            ||Lambda_c0 gamma0||_H2, respectively.
        Svv_minus_Lambda_dec_H1_bound: Bound for
            ||S_vv-Lambda_dec||_(H1->H1).
        Svmu_rho_H1_bound: Bound for ||(S_vmu,rho)||_(R^(n_free+3)->H1),
            using the Euclidean norm on configuration and rotation coordinates.
        kappa: Coefficient satisfying
            ||x||_X <= 2*||Lx||_Y + kappa*||x||_H. The spaces X, Y and H
            use H2, H1 and L2 on the boundary component, respectively,
            and Euclidean norms on the finite components.

    See lem:a-priori-estimate and eqn:a-priori-kappa.
    """
    C_1, b = collar["C_1"], len(base["h_tilde"])
    c_infinity = (1/(2*arb.pi().tanh())).sqrt()
    Gamma_prime = geometry["Gamma_prime_Linf"]
    commutator = (arb.pi()/6).sqrt()*geometry["Gamma_second_L2_max"]
    h_H1 = upper(fourier.Hs_norm(base["h_tilde"], 1)+base["error_H1"])
    h_H2 = upper(geometry["gamma_prime_H2"]
                 +collar["C_2"]*(2*arb.pi()*b).sqrt())
    Svv_minus_Lambda_dec = upper(
        (1+Gamma_prime)*(commutator+C_1)
        +2*Gamma_prime+geometry["Gamma_second_Linf"]
        +c_infinity*(2+geometry["gamma_prime_Linf"])*h_H1)
    pair_H2 = norm([geometry["gamma_prime_H2"], h_H2])
    squared_columns = 4*arb.pi()*b+geometry["Gamma_prime_L2"]**2
    for a, beta_tilde_j in zip(alpha_tilde, beta_tilde):
        velocity = [norm([_sup(fourier.differentiate(a, j)),
                          _sup(fourier.differentiate(beta_tilde_j, j))]) for j in range(3)]
        column = (1+Gamma_prime)*(2+C_1)*(velocity[0]+arb(2).sqrt()*velocity[1]
                                        +velocity[2])*pair_H2
        squared_columns += column**2
    finite_row = upper(squared_columns.sqrt())
    kappa = upper((1+Svv_minus_Lambda_dec)**2+2*(1+finite_row))
    return {"h0_H1": h_H1, "h0_H2": h_H2,
            "Svv_minus_Lambda_dec_H1_bound": Svv_minus_Lambda_dec,
            "Svmu_rho_H1_bound": finite_row, "kappa": kappa}


def run_certificate(case):
    from certificate.util.intlab import inverse_A_bound

    # Load the case and set the interval arithmetic precision.
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    ctx.threads = 4
    choices = settings["linear"]
    candidate = FOLDER / f"input_data/{case}_candidate.json"
    c0, P = load_candidate(candidate)

    # Certify the collar, normalisation error and base DtN approximation.
    collar = appendix.collar_bound(c0, settings["omega"])
    normalization = appendix.normalization_errors(P)
    field = load_mfs(FOLDER / f"input_data/{case}_mfs.json")
    mfs = mfs_fourier_coefficients(c0, field, settings["N"])
    tails = appendix.mfs_tail_bounds(field, mfs["q"], mfs["caps"], settings["N"])
    base = appendix.dtn_approximation(P, normalization["gamma0_minus_P_H2"],
                                     collar["C_1"], mfs, tails)

    # Certify the boundary geometry and frame approximation.
    print("Certifying the boundary and frame", flush=True)
    geometry = boundary_bounds(P, settings["subdivisions"])
    frame = frame_approximation(P, choices["frame_degree"], choices["frame_samples"],
                                coefficient_degree=choices["frame_coefficient_degree"],
                                subdivisions=choices["frame_subdivisions"])

    # Prepare the finite matrix pairings and MFS fitting data.
    assembly = Assembly(P, base, normalization, frame, settings["free_coordinates"],
                        c0, collar["C_1"], settings["omega"], choices["N"], choices["dtn_N"])
    print("Preparing the MFS fitting inverse", flush=True)
    fitter = MFSFitter(c0, choices["fit_degree"], choices["fit_ratio"], choices["dtn_N"])

    # Assemble A one input at a time and accumulate the norm bound for B.
    high_columns = HighColumnNorms(choices["N"])
    for i in range(assembly.nf+assembly.nm):
        phi = assembly.target(i)
        field, mfs = fitter.fit(phi)
        # prop:DtN-error: the fit chooses coefficients; mismatch and tails
        # certify the field independently of the approximate fitting inverse.
        column = appendix.dtn_approximation(phi, assembly.input_error(i), assembly.C_1,
                                            mfs, fitter.tail_bounds(field))
        polynomial, error = assembly.consume(i, column)
        high_columns.add(polynomial, error)
        del phi, field, mfs, column, polynomial
        if (i+1) % 25 == 0:
            print("Columns", i+1, "/", assembly.nf+assembly.nm, flush=True)

    # Include the three rotation columns in the bound for B.
    for polynomial, error in assembly.rotation_columns():
        high_columns.add(polynomial, error)
    bounds = high_columns.bounds()
    del fitter, high_columns, polynomial

    # Certify A^-1, then bound C and the Schur complement.
    inverse = inverse_A_bound(assembly.A, case)
    bounds.update(bound_C(base, geometry, collar["C_1"], choices["N"]))
    bounds.update(schur_bound(inverse, bounds["B_bound"], bounds["C_inverse_bound"]))
    # This margin is a chosen development target, not a theorem's hypothesis.
    assert bounds["schur_eta"] < arb(choices["schur_eta_target"])

    # Compute the a priori coefficient for the stronger inverse estimate.
    bounds.update(a_priori_bound(base, geometry, collar,
                                assembly.alpha_tilde, assembly.beta_tilde))

    # Collect diagnostic bounds and the final strong inverse bound q.
    bounds.update(frame_error_H2=assembly.max_frame_error,
                  fourier_DtN_error_H1=assembly.max_fourier_error,
                  moduli_DtN_error_H1=assembly.max_moduli_error,
                  base_DtN_error_H1=base["error_H1"],
                  entry_radius=max(upper(x.rad()) for x in assembly.A.flat))
    bounds["q"] = upper(2+bounds["kappa"]*bounds["q0"])

    # Save the bounds, input hashes and basis order for the certificate record.
    result = {
        "settings": settings,
        "inputs_sha256": input_hashes(case),
        "dimension": len(assembly.A),
        "basis_order": "circle, frame column, constant/cos1/sin1/...; free_coordinates; rotations x,y,z",
        "bounds": {name: record(value) for name, value in bounds.items()},
        "inverse": {name: record(arb(value)) for name, value in inverse.items()
                    if name != "dimension"},
    }
    (FOLDER / "results").mkdir(exist_ok=True)
    (FOLDER / f"results/{case}_linear_bounds.json").write_text(json.dumps(result, indent=2)+"\n")
    for name in ("B_bound", "C_lower", "schur_eta", "q0", "kappa", "q"):
        print(name, bounds[name].str(16), flush=True)
    return result
