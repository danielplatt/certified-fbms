"""Bounds for collars, normalised boundaries and Dirichlet-to-Neumann maps.

Fourier arrays contain signed Acb coefficients of real-valued functions.
Sobolev norms combine all boundary circles with measure dtheta and use
Euclidean or Frobenius component norms. Returned errors and operator norms
are Arb upper endpoints; geometric enclosures and lower bounds are identified
in the individual docstrings.
"""

import numpy as np
from flint import acb, arb

from . import fourier
from .arithmetic import norm, upper
from .mfs import tail_bounds, tail_weights


def collar_bound(c0, omega, r_star=0):
    """Certify uniform collars and bound the rescaled DtN remainder.

    The collars have width at least omega in the coordinate log(tan(r/2))
    throughout the configuration parameter ball |mu| <= r_star. In the
    prescribed chart, a centre moves by at most atan(r_star), and
    log(tan(r_k/2)) changes by at most r_star. Enlarged radii use
    omega+r_star; cap gaps subtract 2*atan(r_star) for centre motion.
    The function checks that the enlarged caps remain disjoint.

    Args:
        c0: Configuration dictionary with Arb unit centres p, shape (b, 3),
            and angular radii r in radians, shape (b,).
        omega: Positive scalar convertible to Arb; the required logarithmic
            collar width.
        r_star: Non-negative scalar convertible to Arb; the Euclidean
            parameter-ball radius. Zero checks the reference configuration.

    Returns:
        A dictionary containing:
        omega, r_star: The inputs converted to Arb.
        R: NumPy object array of Arb enclosures of enlarged angular radii,
            shape (b,).
        minimum_cap_gap: Positive Arb lower bound for the angular separation
            of the enlarged caps throughout the ball; None for one cap.
        C_1: Scalar Arb upper bound for ||Lambda_c-Lambda_dec||_(L2->H1).
        C_3: Scalar Arb upper bound for ||Lambda_c-Lambda_dec||_(L2->H3).
        C_0: Scalar Arb upper bound for ||Lambda_c-Lambda_dec||_(L2->L2).
        C_2: Scalar Arb upper bound for ||Lambda_c-Lambda_dec||_(L2->H2).
        Here Lambda_c is the rescaled DtN operator and Lambda_dec multiplies mode n
        by |n|. All operator bounds use omega and are uniform on the ball.

    See eqn:conformal_collar_width, lem:decoupled-collar and
    cor:decoupled-explicit-bounds. The uniform collar condition is stated
    immediately before lem:configuration-bounds.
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
    C_1 = upper((1 + 4 / (arb(2).exp() * omega**2)).sqrt() / omega)
    C_2 = upper((1 + 8 / (arb(2).exp() * omega**2)
                       + 256 / (arb(4).exp() * omega**4)).sqrt() / omega)
    C_3 = upper((1 + 12 / (arb(2).exp() * omega**2)
                 + 768 / (arb(4).exp() * omega**4)
                 + 46656 / (arb(6).exp() * omega**6)).sqrt() / omega)
    return {"omega": omega, "r_star": r_star, "R": R, "C_1": C_1,
            "C_3": C_3,
            "C_0": upper(1 / omega), "C_2": C_2,
            "minimum_cap_gap": min(gaps, default=None)}


def boundary_normalization_bounds(gamma0_H2, Gamma_H2, r):
    """Bound the normalised boundary and its derivative for ||v||_H2 <= r.

    Write gamma_v = (gamma0 + Gamma*v)/sqrt(1+|v|^2), where gamma0 has
    unit length and the columns of Gamma are orthonormal and perpendicular
    to gamma0. Here gamma0 is R3-valued and v is R2-valued on the boundary
    circles; D_v gamma_v is the pointwise 3-by-2 derivative matrix.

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
            and j=1,2.
        gamma_H2: Upper bound for ||gamma_v||_H2.
        D_v_gamma_H2: Upper bound for ||D_v gamma_v||_H2.

    See lem:boundary-normalization.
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
    """Bound the rescaled DtN operator and its configuration dependence.

    Write Lambda_mu for the rescaled DtN operator at configuration parameter
    mu, and dLambda_mu[eta] for its derivative in direction eta.

    Args:
        C_c: Scalar Arb bound from configuration_bounds, uniform on the ball.
            At each configuration derivative order 0,1,2, it bounds the sum
            of the Linfinity norms of the configuration derivatives of the
            scaled normal and tangential velocities, contracted with unit
            parameter directions. Scaling divides each velocity by sin(r_k),
            where r_k is circle k's angular radius.
        collar: Dictionary from collar_bound for the same parameter ball,
            supplying C_1 and C_3.

    Returns:
        A dictionary of scalar Arb upper endpoints. All operator norms
        below are from H2 to H1 and are uniform on the parameter ball:
        Lambda_H2_to_H1: Bound for ||Lambda_mu||.
        C_Lambda: Common coefficient in
            ||dLambda_mu[eta]|| <= C_Lambda*|eta| and
            ||Lambda_mu-Lambda_nu|| <= C_Lambda*|mu-nu|.
        dLambda_difference_slope: Coefficient in
            ||dLambda_mu[eta]-dLambda_nu[eta]||
            <= dLambda_difference_slope*|mu-nu|*|eta|.

    See prop:DtN-differences.
    """
    C_3 = collar["C_3"]
    C_Lambda = upper(6*C_c*C_3*(2+C_3))
    return {"Lambda_H2_to_H1": upper(1+collar["C_1"]),
            "C_Lambda": C_Lambda,
            "dLambda_difference_slope": upper(
                C_Lambda*(1+12*C_c*(1+C_3)))}


def mfs_tail_bounds(field, q, caps, N):
    """Bound the infinite Fourier tails of an MFS trace and its DtN remainder.

    Write f_tilde for the field's boundary trace and
    DtN_difference=Lambda_c-Lambda_dec, where Lambda_c is the rescaled DtN
    operator and Lambda_dec multiplies mode n by |n|. Both tails include
    all modes |n| > N.

    Args:
        field: MFS dictionary with an Arb charge array a of shape
            (n_sources, dimension). The exact charges must sum to zero.
        q: Acb ratios from source_fourier_factors, shape (b, n_sources),
            with moduli bounded strictly below one.
        caps: Integer array of shape (n_sources,), giving the zero-based
            containing-cap index of each source. q and caps must describe
            the same domain and ordered sources as field.
        N: Largest retained Fourier mode, a non-negative integer.

    Returns:
        A dictionary of scalar Arb upper endpoints, over all b circles:
        f_tilde_tail_L2: Bound for the L2 norm of the infinite tail of f_tilde.
        DtN_difference_f_tilde_tail_H1: Bound for the H1 norm of the
            infinite tail of DtN_difference f_tilde.

    See prop:mfs-truncation-bounds.
    """
    assert q.shape[1] == len(field["a"])
    return tail_bounds(field, tail_weights(q, caps, N))


def normalization_errors(P):
    """Bound errors from normalising P to gamma0=P/|P|.

    Args:
        P: NumPy object array of Acb Fourier coefficients, shape
            (b, 2*M+1, 3), with signed modes -M,...,M and M >= 1.
            Assumed to enclose conjugate-symmetric coefficients of an
            R3-valued polynomial on each of the b boundary circles.

    Returns:
        A dictionary of Arb upper endpoints, scalar except for the array:
        delta: Scalar bound for |||P|^2-1||_Linfinity, obtained from the
            largest per-circle coefficient l1 norm. Checked to be finite
            and less than one, ensuring P never vanishes.
        gamma0_minus_P_derivative_L2: NumPy object array of shape (3,)
            bounding ||partial_theta^j(gamma0-P)||_L2 for j=0,1,2.
        gamma0_minus_P_H2: Scalar bound for ||gamma0-P||_H2, using squared
            derivative weights 1,2,1.
        inverse_length_Linf: Scalar bound for |||P|^-1||_Linfinity.
        inverse_length_prime_Linf: Scalar bound for
            ||partial_theta(|P|^-1)||_Linfinity.

    Linfinity bounds hold uniformly over all circles.

    See lem:normalization-trace-errors and eqn:reciprocal-bounds.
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


def trace_mismatch(phi, mfs, tails):
    """Bound the L2 mismatch between a polynomial phi and an MFS trace f_tilde.

    Pi_N retains modes |n| <= N.

    Args:
        phi: NumPy object array of Acb coefficients, shape
            (b, 2*M+1, dimension), in signed modes -M,...,M.
        mfs: Dictionary containing Pi_N_f_tilde, an Acb coefficient array
            of shape (b, 2*N+1, dimension) enclosing trace modes -N,...,N.
            Both arrays must represent real-valued functions, with M <= N.
        tails: Dictionary containing the scalar Arb upper bound f_tilde_tail_L2
            for the same trace's omitted modes |n| > N.

    Returns:
        A dictionary of scalar Arb upper endpoints, over all b circles:
        phi_minus_Pi_N_f_tilde_L2: Bound for ||phi-Pi_N f_tilde||_L2.
        phi_minus_f_tilde_L2: Bound for ||phi-f_tilde||_L2, including the
            infinite tail.

    See prop:mfs-truncation-bounds.
    """
    N = fourier.degree(mfs["Pi_N_f_tilde"])
    assert N >= fourier.degree(phi)
    finite = fourier.Hs_norm(fourier.pad(phi, N) - mfs["Pi_N_f_tilde"])
    return {"phi_minus_Pi_N_f_tilde_L2": finite,
            "phi_minus_f_tilde_L2": norm([finite, tails["f_tilde_tail_L2"]])}


def dtn_polynomial(phi, mfs):
    """Return Lambda_dec phi plus the fitted DtN correction through the MFS cutoff."""
    correction = mfs["Pi_N_DtN_difference_f_tilde"]
    return fourier.pad(fourier.Lambda_dec(phi), fourier.degree(correction)) + correction


def dtn_approximation(phi, f_minus_phi_H2, C_1, mfs, tails):
    """Approximate the rescaled DtN action on a boundary function f.

    Write DtN_difference=Lambda_c-Lambda_dec, where Lambda_c is the rescaled
    DtN operator and Lambda_dec multiplies mode n by |n|. For the MFS trace
    f_tilde, form h_tilde = Lambda_dec phi + Pi_N DtN_difference f_tilde,
    with Pi_N retaining modes |n| <= N.

    Args:
        phi: NumPy object array of Acb coefficients of a real-valued polynomial,
            shape (b, 2*M+1, dimension), in signed modes -M,...,M.
        f_minus_phi_H2: Scalar Arb upper bound for ||f-phi||_H2, supplied
            and justified by the caller.
        C_1: Scalar Arb upper bound for ||Lambda_c-Lambda_dec||_(L2->H1).
        mfs: Dictionary containing Pi_N_f_tilde and
            Pi_N_DtN_difference_f_tilde, Acb coefficient arrays of shape
            (b, 2*N+1, dimension), with M <= N. They must enclose modes
            -N,...,N of the same trace f_tilde and DtN_difference f_tilde.
        tails: Dictionary containing scalar Arb upper bounds
            f_tilde_tail_L2 and DtN_difference_f_tilde_tail_H1 for the same
            field, domain and cutoff N.

    Returns:
        A dictionary containing:
        h_tilde: Acb coefficient array, shape (b, 2*N+1, dimension),
            enclosing the approximating polynomial in modes -N,...,N.
        phi_minus_Pi_N_f_tilde_L2: Scalar Arb upper bound for
            ||phi-Pi_N f_tilde||_L2.
        phi_minus_f_tilde_L2: Scalar Arb upper bound for ||phi-f_tilde||_L2.
        input_error_H1: Scalar Arb upper bound for ||Lambda_c(f-phi)||_H1.
        trace_error_H1: Scalar Arb upper bound for
            ||(Lambda_c-Lambda_dec)(phi-f_tilde)||_H1.
        tail_error_H1: The supplied DtN_difference_f_tilde_tail_H1 bound.
        error_H1: Scalar Arb upper bound for ||Lambda_c f-h_tilde||_H1.

    See prop:DtN-error.
    """
    mismatch = trace_mismatch(phi, mfs, tails)
    input_error = upper((1 + C_1) * f_minus_phi_H2)
    trace_error = upper(C_1 * mismatch["phi_minus_f_tilde_L2"])
    tail_error = tails["DtN_difference_f_tilde_tail_H1"]
    return {
        "h_tilde": dtn_polynomial(phi, mfs),
        **mismatch,
        "input_error_H1": input_error,
        "trace_error_H1": trace_error,
        "tail_error_H1": tail_error,
        "error_H1": upper(input_error + trace_error + tail_error),
    }


def boundary_projection(P, H, normalization, Gamma_prime_Linf):
    """Bound the H1 norm of a polynomial's components in the tangent frame.

    Set gamma0=P/|P|. The columns of Gamma form a pointwise orthonormal
    frame perpendicular to gamma0; Gamma^T H gives the two frame components.

    Args:
        P: NumPy object array of Acb coefficients, shape (b, 2*M+1, 3),
            in signed modes -M,...,M; represents a non-vanishing R3-valued
            polynomial on each circle.
        H: NumPy object array of Acb coefficients, shape (b, 2*N+1, 3),
            in signed modes -N,...,N; represents an R3-valued polynomial.
        normalization: Dictionary from normalization_errors(P), supplying
            inverse_length_Linf and inverse_length_prime_Linf, upper bounds
            for |||P|^-1||_Linfinity and ||partial_theta(|P|^-1)||_Linfinity.
        Gamma_prime_Linf: Scalar Arb upper bound for
            ||partial_theta Gamma||_Linfinity, using the Frobenius matrix
            norm and the supremum over all circles.

    Returns:
        A dictionary of scalar Arb upper endpoints, over all b circles:
        P_cross_H_H1: Bound for ||P cross H||_H1.
        Gamma_T_H_H1: Bound for ||Gamma^T H||_H1.

    See lem:boundary-projection.
    """
    P_cross_H_H1 = fourier.Hs_norm(fourier.cross(P, H), 1)
    bound = upper(
        (1 + Gamma_prime_Linf)
        * (normalization["inverse_length_Linf"]
           + normalization["inverse_length_prime_Linf"])
        * P_cross_H_H1)
    return {"P_cross_H_H1": P_cross_H_H1, "Gamma_T_H_H1": bound}
