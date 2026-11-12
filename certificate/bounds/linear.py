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
from certificate.util.intlab import inverse_A_bound
from certificate.util.mfs import load_mfs, mfs_fourier_coefficients


def _sup(f):
    return max(fourier.coefficient_l1(f))


def _project_frame(G, f):
    """The complete Fourier polynomial G^T f, without truncating products."""
    return np.stack([fourier.dot(G[:, :, :, a], f) for a in range(2)], axis=2)


def real_coefficients(f, degree):
    """One circle's vector polynomial in the orthonormal real basis."""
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
    """Scalar constant/cosine/sine polynomials, with their actual degrees."""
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
    """Enclose A and produce B* columns in the manuscript's basis order.

    Fourier indices run through circle, frame column, constant/cos1/sin1/...
    before the free configuration coordinates and the three rotations.
    One triangle of A is enclosed and reflected by exact Hessian symmetry.
    Finite pairings use quadrature-enclosed coefficients of Gamma; G is
    used only for DtN input approximations and the polynomial B* columns.
    """

    def __init__(self, P, base, normalization, frame, free, c0, C_1, omega, N, dtn_N):
        self.base, self.frame = base, frame
        self.C_1, self.omega = C_1, arb(omega)
        self.b, self.nm = len(P), len(free)
        self.scalars, self.mode_labels = local_basis(N)
        self.modes = len(self.scalars)
        self.labels = [(k, a, m) for k in range(self.b) for a in range(2)
                       for m in range(self.modes)]
        self.nf = len(self.labels)
        self.A = np.full((self.nf+self.nm+3,)*2, arb(0), dtype=object)
        (self.alpha_tilde, self.beta_tilde,
         self.d_alpha_tilde, self.d_beta_tilde) = scaled_configuration_velocities(c0, free)
        self.circles = [raw//3 for raw in free]
        self.P_prime = fourier.differentiate(P)
        h_tilde = base["h_tilde"]
        self.potential = fourier.dot(P, h_tilde)
        self.stress = fourier.add(fourier.dot(self.P_prime, self.P_prime), -fourier.dot(h_tilde, h_tilde))
        self.mixed = fourier.dot(self.P_prime, h_tilde)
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
        self.errors = normalization["gamma0_minus_P_derivative_L2"]
        self.pair_error = norm([self.errors[1], self.errors[2], base["error_H1"]])
        self.pair = norm([fourier.Hs_norm(self.P_prime, 1), fourier.Hs_norm(h_tilde, 1)])
        self.h_tilde_sup = _sup(h_tilde)
        self.frame_error = norm(frame["derivative_L2"][:, 0])
        self.frame_errors = [basis_errors(frame, k, self.mode_labels[m][0])
                             for k, a, m in self.labels]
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
        self.fm_first = []
        for k, g in zip(self.circles, self.gminus):
            # Integration by parts leaves a finite pairing with exact Gamma.
            self.fm_first.append(-self.pairing_matrices[k]*real_coefficients(
                fourier.differentiate(g), self.pairing_degree))
        self.max_frame_error = max(upper(norm([e[0], arb(2).sqrt()*e[1], e[2]]))
                                   for e in self.frame_errors)
        self.max_fourier_error, self.max_moduli_error = arb(0), arb(0)

    def target(self, i):
        """The polynomial G phi_i or alpha_tilde_j*h_tilde+beta_tilde_j*P'."""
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
        """The H2 input error in prop:DtN-error; zero for moduli inputs."""
        if i >= self.nf:
            return arb(0)
        e = self.frame_errors[i]
        return norm([e[0], arb(2).sqrt()*e[1], e[2]])

    def consume(self, i, column):
        """Fill A and return this column's polynomial and L2 error for B*.

        The error formulas are eqn:fourier-fourier-calculation,
        lem:configuration-linearisation and eqn:B-Fourier-columns /
        eqn:B-moduli-columns. An H1 DtN error also bounds the L2 error.
        All B* products retain their full degree before the high projection.
        """
        h_tilde, error = column["h_tilde"], column["error_H1"]
        G = self.frame["G"]
        if i < self.nf:
            self.max_fourier_error = max(self.max_fourier_error, error)
            k, a, m = self.labels[i]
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
            for j in range(3):
                rho = self.frame["coefficients"][k:k+1, :, j, 1-a]
                value = (-1 if a == 0 else 1)*fourier.inner_product(self.scalars[m], rho)
                self.A[i, self.nf+self.nm+j] = self.A[self.nf+self.nm+j, i] = value
            polynomial = _project_frame(G, h_tilde)
            correction = fourier.product(self.potential[k:k+1], self.scalars[m])
            degree = max(fourier.degree(polynomial), fourier.degree(correction))
            polynomial = fourier.pad(polynomial, degree)
            polynomial[k:k+1, :, a] -= fourier.pad(correction, degree)
            B_error = upper(error+_sup(h_tilde)*self.frame_error+_sup(self.scalars[m])*(
                self.base["error_H1"]+self.h_tilde_sup*self.errors[0]))
        else:
            j = i-self.nf
            self.max_moduli_error = max(self.max_moduli_error, error)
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
            local = -fourier.differentiate(self.gminus[j])
            degree = max(fourier.degree(local), fourier.degree(h_tilde))
            H = -fourier.pad(h_tilde, degree)
            k = self.circles[j]
            H[k:k+1] += fourier.pad(local, degree)
            polynomial = _project_frame(G, H)
            B_error = upper(error+_sup(H)*self.frame_error+(2+self.C_1)*(
                self.velocity[j]+self.velocity_prime[j])*self.pair_error)
        return polynomial, B_error

    def rotation_columns(self):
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
    """High-block coercivity by comparison with Lambda_dec, whose modes exceed N.

    Return a lower endpoint for C and an upper endpoint for ||C^-1||.
    The commutator and Sobolev constants are those in
    prop:fourier-products-commutators.
    """
    c_infinity = (1/(2*arb.pi().tanh())).sqrt()
    commutator = upper((arb.pi()/6).sqrt()*geometry["Gamma_second_L2_max"])
    potential = upper(_sup(base["h_tilde"])+c_infinity*base["error_H1"])
    lower = (N+1-commutator-C_1-potential).lower()
    assert lower > 0
    return {"commutator_L2": commutator, "potential_Linfinity": potential,
            "C_lower": lower, "C_inverse_bound": upper(1/lower)}


def schur_bound(inverse, B, C_inverse):
    """prop:L2-inverse-bound: use the positive spectral edge of A^-1.

    B C^-1 B* is positive semidefinite. Along A-t B C^-1 B*, negative
    eigenvalues stay at least as far from zero, while positive eigenvalues
    stay >= 1/max(sigma(A^-1))-||B||^2||C^-1||. Thus the large negative
    inverse eigenvalue does not enter the Schur smallness condition.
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
    """lem:a-priori-estimate, with the manuscript's product Sobolev norms.

    h0=Lambda gamma0 is bounded in H1 by its certified approximation, and
    in H2 by Lambda_dec gamma0+(Lambda_c-Lambda_dec)gamma0. On each circle
    |gamma0|=1. The rotation column square sum is
    ||Gamma||_H1^2=4*pi*b+||Gamma'||_L2^2.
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
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    ctx.threads = 4
    choices = settings["linear"]
    candidate = FOLDER / f"input_data/{case}_candidate.json"
    c0, P = load_candidate(candidate)
    collar = appendix.collar_bound(c0, arb(settings["omega"]))
    normalization = appendix.normalization_errors(P)
    field = load_mfs(FOLDER / f"input_data/{case}_mfs.json")
    mfs = mfs_fourier_coefficients(c0, field, settings["N"])
    tails = appendix.mfs_tail_bounds(field, mfs["q"], mfs["caps"], settings["N"])
    base = appendix.dtn_approximation(P, normalization["gamma0_minus_P_H2"],
                                     collar["C_1"], mfs, tails)
    print("Certifying the boundary and frame", flush=True)
    geometry = boundary_bounds(P, settings["subdivisions"])
    frame = frame_approximation(P, choices["frame_degree"], choices["frame_samples"],
                                coefficient_degree=choices["frame_coefficient_degree"],
                                strip_width=choices["frame_strip_width"])
    assembly = Assembly(P, base, normalization, frame, settings["free_coordinates"],
                        c0, collar["C_1"], settings["omega"], choices["N"], choices["dtn_N"])
    print("Preparing the MFS fitting inverse", flush=True)
    fitter = MFSFitter(c0, choices["fit_degree"], choices["fit_ratio"], choices["dtn_N"])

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
    for polynomial, error in assembly.rotation_columns():
        high_columns.add(polynomial, error)
    bounds = high_columns.bounds()
    del fitter, high_columns, polynomial
    print("Certifying the inverse with INTLAB", flush=True)
    inverse = inverse_A_bound(assembly.A, FOLDER / f"results/linear/{case}")
    bounds.update(bound_C(base, geometry, collar["C_1"], choices["N"]))
    bounds.update(schur_bound(inverse, bounds["B_bound"], bounds["C_inverse_bound"]))
    # This margin is a chosen development target, not a theorem's hypothesis.
    assert bounds["schur_eta"] < arb(choices["schur_eta_target"])
    bounds.update(a_priori_bound(base, geometry, collar,
                                assembly.alpha_tilde, assembly.beta_tilde))
    bounds.update(frame_error_H2=assembly.max_frame_error,
                  fourier_DtN_error_H1=assembly.max_fourier_error,
                  moduli_DtN_error_H1=assembly.max_moduli_error,
                  base_DtN_error_H1=base["error_H1"],
                  entry_radius=max(upper(x.rad()) for x in assembly.A.flat))
    bounds["q"] = upper(2+bounds["kappa"]*bounds["q0"])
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
