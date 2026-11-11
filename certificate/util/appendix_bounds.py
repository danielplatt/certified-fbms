"""Computable bounds from the manuscript's Fourier appendix.

All returned errors and norms are upper endpoints. Fourier polynomials retain
their signed Acb coefficients until a bound explicitly takes a norm.
"""

import numpy as np
from flint import acb, arb

from . import fourier
from .arithmetic import norm, upper
from .mfs import tail_bounds, tail_weights


def collar_bound(c0, omega, r_star=0):
    """lemma:collar-estimate and prop:configuration-collars.

    Certify the same width omega for every |mu| <= r_star. In the prescribed
    chart a centre moves by at most atan(r_star), and log(tan(r_k/2)) changes
    by at most r_star. Thus choose R_k using omega+r_star and subtract
    2*atan(r_star) from each base-point cap gap. These inequalities certify
    disjoint enlarged caps centred at the moving centres and collar width at
    least omega. The operator constants use omega, not omega+r_star.

    The default r_star=0 is the original single-configuration certificate.
    The minimum cap gap is None for one cap.
    """
    omega, r_star = arb(omega), arb(r_star)
    assert omega.is_finite() and omega > 0
    assert r_star.is_finite() and r_star >= 0
    p, r = c0["p"], c0["r"]
    R = np.asarray([2 * ((omega+r_star).exp() * (radius / 2).tan()).atan()
                    for radius in r], dtype=object)
    assert all(0 < radius < enlarged < arb.pi()
               for radius, enlarged in zip(r, R))
    gaps = []
    for k in range(len(p)):
        for l in range(k):
            # acos is decreasing; clipping its upper input at 1 also handles
            # rounding enclosures of exactly coincident or antipodal centres.
            cosine = min(upper(sum(p[k] * p[l])), arb(1))
            distance = cosine.acos().lower()
            gap = distance - R[k] - R[l] - 2*r_star.atan()
            assert gap.is_finite() and gap > 0
            gaps.append(gap.lower())
    C_R = upper((1 + 4 / (arb(2).exp() * omega**2)).sqrt() / omega)
    R_L2_to_H2 = upper((1 + 8 / (arb(2).exp() * omega**2)
                       + 256 / (arb(4).exp() * omega**4)).sqrt() / omega)
    C_R3 = upper((1 + 12 / (arb(2).exp() * omega**2)
                 + 768 / (arb(4).exp() * omega**4)
                 + 46656 / (arb(6).exp() * omega**6)).sqrt() / omega)
    return {"omega": omega, "r_star": r_star, "R": R, "C_R": C_R,
            "C_R3": C_R3,
            "R_L2_to_L2": upper(1 / omega), "R_L2_to_H2": R_L2_to_H2,
            "minimum_cap_gap": min(gaps, default=None)}


def boundary_normalization_bounds(gamma0_H2, Gamma_H2, r):
    """Bound the normalised boundary and its derivative for ||v||_H2 <= r.

    Write gamma_v = (gamma0 + Gamma*v)/sqrt(1+|v|^2), where gamma0 has
    unit length and the columns of Gamma are orthonormal and perpendicular
    to gamma0.
    D_v gamma_v denotes the pointwise 3-by-2 derivative matrix; H2 norms
    of matrix-valued functions use the Frobenius matrix norm.

    Args:
        gamma0_H2: Scalar Arb upper bound for ||gamma0||_H2.
        Gamma_H2: Scalar Arb upper bound for ||Gamma||_H2.
        r: Scalar Arb radius of the perturbation ball, satisfying
            r >= 0 and 8*c_infinity*r <= 1.

    Returns:
        A dictionary of scalar Arb upper endpoints, uniform on the ball:
        c_infinity: Upper bound for the H1-to-Linfinity embedding constant
            1/sqrt(2*tanh(pi)).
        product_constant: Constant in ||f*g||_Hj <= product_constant
            * ||f||_H2 * ||g||_Hj, for j=1,2.
        normalization_slope: Coefficient in
            ||gamma_v-gamma0||_H2 + ||D_v gamma_v-Gamma||_H2
            <= normalization_slope * ||v||_H2.
        reciprocal_slope: Multiplication by (1+|v|^2)^(-p)-1 has operator
            norm at most reciprocal_slope * ||v||_H2 on Hj, for p=1,3/2,2
            and j=1,2. Multiplication by (1+|v|^2)^(-p) has norm at most 2.
        gamma_H2: Upper bound for ||gamma_v||_H2.
        D_v_gamma_H2: Upper bound for ||D_v gamma_v||_H2.

    See prop:boundary-normalization.
    """
    c_infinity = (1/(2*arb.pi().tanh())).sqrt()
    assert r >= 0 and 8*c_infinity*r <= 1
    slope = upper(12*c_infinity*(gamma0_H2+Gamma_H2))
    return {"c_infinity": upper(c_infinity),
            "product_constant": upper(4*c_infinity),
            "normalization_slope": slope,
            "reciprocal_slope": upper(12*c_infinity),
            "gamma_H2": upper(gamma0_H2+slope*r),
            "D_v_gamma_H2": upper(Gamma_H2+slope*r)}


def dtn_difference_bounds(C_c, collar):
    """prop:DtN-differences, with operator norms H2 -> H1.

    C_Lambda bounds both the first parameter derivative per unit direction
    and the difference of Lambda per unit parameter displacement. The last
    constant bounds differences of first derivatives, divided by both norms.
    Degree-one velocity coefficients cancel the pure-D terms in the shape
    derivative. The remaining R terms use the uniform L2 -> H3 bound.

    More explicitly, the canceled shape derivative is
      (beta Rf)' - D(alpha Rf) - R(alpha Df+beta f') - R(alpha Rf).
    A degree-one scalar multiplier has norm at most 2,4,6 times its Linf
    norm on H1,H2,H3, respectively. With M=C_R3 this gives the stronger
    bound ||partial_eta R||_(H1->H2) <= C_c*(7*M+M^2)*|eta|
    <= C_Lambda*|eta|. Integration also bounds R_mu-R_nu in H1->H2.
    In the difference of the displayed shape formulas, coefficient changes
    cost C_Lambda, while changes of R cost at most
    C_c*C_Lambda*(6+3*M) <= 12*C_c*C_Lambda*(1+M), per |mu-nu|*|eta|.
    This is why differentiating the products does not lose a derivative.
    """
    C_R3 = collar["C_R3"]
    C_Lambda = upper(6*C_c*C_R3*(2+C_R3))
    return {"Lambda_H2_to_H1": upper(1+collar["C_R"]),
            "C_Lambda": C_Lambda,
            "dLambda_difference_slope": upper(
                C_Lambda*(1+12*C_c*(1+C_R3)))}


def mfs_tail_bounds(field, q, caps, N):
    """prop:I-Pi-t-bound: L2 trace tail and H1 remainder tail.

    Bounds on individual circles are square-summed. Only outside-cap sources
    contribute to the remainder tail.
    """
    assert q.shape[1] == len(field["a"])
    return tail_bounds(field, tail_weights(q, caps, N))


def normalization_errors(P):
    """prop:normalization-trace-errors, with the manuscript's single delta.

    For e=P.P-1, degree(e)<=2M gives ||e'||_infinity<=2M*delta and
    (|P|^-1)'=-e'/(2|P|^3). The H2 norm squares have weights 1, 2, 1.
    """
    M = fourier.degree(P)
    assert M >= 1
    defect = fourier.dot(P, P)
    defect[:, fourier.degree(defect)] -= acb(1)
    delta = max(fourier.coefficient_l1(defect))
    assert delta.is_finite() and 0 <= delta < 1
    P_L2 = fourier.Hs_norm(P)
    errors = np.asarray([
        upper(delta * (3 * M)**j * P_L2 / (2 * (1 - delta)**(j + 1)))
        for j in range(3)
    ], dtype=object)
    return {
        "delta": delta,
        "gamma0_minus_P_derivative_L2": errors,
        "gamma0_minus_P_H2": upper((errors[0]**2 + 2 * errors[1]**2
                                    + errors[2]**2).sqrt()),
        "inverse_length_Linf": upper(1 / (1 - delta).sqrt()),
        "inverse_length_prime_Linf": upper(M * delta / ((1 - delta)
                                                       * (1 - delta).sqrt())),
    }


def trace_mismatch(Q, mfs, tails):
    """prop:I-Pi-t-bound: finite Fourier mismatch plus the orthogonal tail.

    mfs contains Pi_N_t; tails contains t_tail_L2 from mfs_tail_bounds.
    """
    N = fourier.degree(mfs["Pi_N_t"])
    assert N >= fourier.degree(Q)
    finite = fourier.Hs_norm(fourier.pad(Q, N) - mfs["Pi_N_t"])
    return {"Q_minus_Pi_N_t_L2": finite,
            "Q_minus_t_L2": norm([finite, tails["t_tail_L2"]])}


def dtn_approximation(Q, f_minus_Q_H2, C_R, mfs, tails):
    """prop:DtN-error: h_hat and a ceiling for ||Lambda f-h_hat||_H1.

    The caller certifies ||f-Q||_H2 <= f_minus_Q_H2. The three terms of
    eqn:DtN-approximation remain separate in the returned dictionary.
    """
    N = fourier.degree(mfs["Pi_N_Rt"])
    mismatch = trace_mismatch(Q, mfs, tails)
    input_error = upper((1 + C_R) * f_minus_Q_H2)
    trace_error = upper(C_R * mismatch["Q_minus_t_L2"])
    tail_error = tails["Rt_tail_H1"]
    return {
        "h_hat": fourier.pad(fourier.D(Q), N) + mfs["Pi_N_Rt"],
        **mismatch,
        "input_error_H1": input_error,
        "trace_error_H1": trace_error,
        "tail_error_H1": tail_error,
        "error_H1": upper(input_error + trace_error + tail_error),
    }


def boundary_projection(P, H, normalization, Gamma_prime_Linf):
    """prop:boundary-projection: bound ||Gamma^T H||_H1 for polynomial H."""
    P_cross_H_H1 = fourier.Hs_norm(fourier.cross(P, H), 1)
    bound = upper(
        (1 + Gamma_prime_Linf)
        * (normalization["inverse_length_Linf"]
           + normalization["inverse_length_prime_Linf"])
        * P_cross_H_H1)
    return {"P_cross_H_H1": P_cross_H_H1, "Gamma_T_H_H1": bound}
