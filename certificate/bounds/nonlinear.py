"""Certify the nonlinear remainder bound in the unscaled X and Y norms.

For N(x)=F(x)-F(0)-Lx, the output K satisfies
    ||N(x)-N(y)||_Y <= K ||x-y||_X,  ||x||_X, ||y||_X <= r.
In particular K already includes the radius r. The calculations below
implement the block estimates in the manuscript's nonlinear proof.
No saved residual or linear result is an input to this certificate.

See prop:nonlinear.
"""

import json

from flint import arb, ctx

from certificate.util.appendix_bounds import (
    boundary_normalization_bounds, collar_bound, dtn_difference_bounds,
)
from certificate.util.arithmetic import record, upper
from certificate.util.boundary import boundary_bounds
from certificate.util.configuration import configuration_bounds
from certificate.util.input import FOLDER, input_hashes, load_candidate, load_settings


def nonlinear_block_bounds(gamma0_H2, Gamma_H2, r, C_c, normalization, dtn):
    """Bound the three block differences S(x)-S(0) per unit ||x||_X.

    Args:
        gamma0_H2, Gamma_H2: Scalar Arb upper bounds for the H2 norms of
            gamma0 and Gamma; the matrix norm for Gamma is Frobenius.
        r: Positive scalar Arb radius of the ball ||x||_X <= r.
        C_c: Scalar Arb bound from configuration_bounds, valid on this ball.
        normalization: Dictionary from boundary_normalization_bounds for
            these norm bounds and r.
        dtn: Dictionary from dtn_difference_bounds, valid for |mu| <= r.

    Returns:
        A tuple (bounds, vv_terms, mumu_terms) of dictionaries of scalar
        Arb upper bounds, uniform on ||x||_X <= r.
        bounds contains S_vv_slope, S_vmu_slope and S_mumu_slope: coefficients
        multiplying ||x||_X in the block operator bounds H2 -> H1,
        Euclidean -> H1 and Euclidean -> Euclidean, respectively. It also
        contains intermediate H1 norm bounds and difference slopes for
        h_x=Lambda_{c_mu} gamma_v and its configuration derivative; derivative
        bounds use unit configuration directions, and difference slopes
        multiply ||x||_X.
        vv_terms and mumu_terms contain the individual contributions to
        S_vv_slope and S_mumu_slope, respectively.

    See prop:nonlinear.
    """
    # eqn:normalization-product and lem:boundary-normalization.
    C = normalization["product_constant"]
    E = normalization["normalization_slope"]
    # H2 norm bounds for gamma0, Gamma, gamma_v and D_v gamma_v.
    g0, G = gamma0_H2, Gamma_H2
    g, J = normalization["gamma_H2"], normalization["D_v_gamma_H2"]
    L, C_Lambda = dtn["Lambda_H2_to_H1"], dtn["C_Lambda"]
    # H1 bounds for h_x, h_0 and (h_x-h_0)/||x||_X:
    # eqn:DtN-differences-1, eqn:DtN-differences-3, lem:boundary-normalization.
    h, h0 = upper(L*g), upper(L*g0)
    d_h = upper(L*E + C_Lambda*g0)
    # T bounds ||partial_eta h_x||_H1 for |eta|=1; d_T bounds its difference
    # from x=0 per ||x||_X: eqn:DtN-differences-2, eqn:DtN-differences-4.
    T = upper(C_Lambda*g)
    d_T = upper(C_Lambda*E + dtn["dLambda_difference_slope"]*g0)

    vv_terms = {
        # eqn:Svv-term1, bounded in eqn:Svv-estimate1.
        "principal": upper(C**2*(L*(J+G)*E + C_Lambda*G*J)),
        # eqn:Svv-term2, bounded in eqn:Svv-estimate2.
        "cross": upper(4*C**3*G*h),
        # eqn:Svv-term3, bounded in eqn:Svv-estimate3.
        "potential": upper(C**2*(normalization["reciprocal_slope"]*g*h
                                   + E*h + g0*d_h)),
        # eqn:Svv-term4, bounded in eqn:Svv-estimate4.
        "quadratic_v": upper(6*C**4*g*h*r),
    }
    # eqn:Svmu-splitting and eqn:Svmu-estimate.
    vmu = upper(C*(E*T+G*d_T))
    mumu_terms = {
        # eqn:20261114a.
        "gamma_square": upper(C_c*(g*g + E*(g+g0))/2),
        # eqn:20261114b and eqn:quadratic-DtN-difference.
        "h_square": upper(C_c*(h*h + d_h*(h+h0))/2),
        # eqn:20261114d and eqn:20261114e.
        "gamma_h": upper(C_c*(g*h + E*h + g0*d_h)),
        # The remaining terms from prop:linearisation-general are not yet
        # written in prop:nonlinear. For unit configuration directions use
        # a<f,t>-a0<f0,t0> = (a-a0)<f,t>+a0<f-f0,t>+a0<f0,t-t0>,
        # with (a,f,t)=(alpha_tilde,h_x,partial_eta h_x) or
        # (beta_tilde,gamma_v',partial_eta h_x), then Cauchy--Schwarz and
        # lem:configuration-bounds.
        "h_derivative": upper(C_c*(h*T + d_h*T + h0*d_T)),
        "gamma_derivative": upper(C_c*(g*T + E*T + g0*d_T)),
    }
    bounds = {
        "h_x_H1": h, "h_0_H1": h0, "h_difference_slope": d_h,
        "partial_mu_h_H1": T, "partial_mu_h_difference_slope": d_T,
        "S_vv_slope": upper(sum(vv_terms.values(), arb(0))),
        "S_vmu_slope": vmu,
        "S_mumu_slope": upper(sum(mumu_terms.values(), arb(0))),
    }
    return bounds, vv_terms, mumu_terms


def nonlinear_lipschitz_bound(r, S_vv_slope, S_vmu_slope, S_mumu_slope):
    """Assemble the blocks and integrate DN along the segment from y to x.

    For z=(w,eta,l), the first two component norms of (DF(x)-DF(0))z
    are bounded by ||x||_X times
      [[a,b],[b,c]] (||w||_H2, |eta|),
    where a,b,c are the three input slopes. The rotation blocks cancel.
    The symmetric nonnegative 2-by-2 matrix has norm at most its maximum
    row sum, b+max(a,c); Cauchy--Schwarz then uses the product norm of z.
    On the convex ball X_r, integration gives K=r*(b+max(a,c)).
    """
    return upper(r*(S_vmu_slope+max(S_vv_slope, S_mumu_slope)))


def compute_nonlinear(c0, P, free_coordinates, settings):
    """Compute the nonlinear Lipschitz bound from the current candidate.

    See prop:nonlinear.
    """
    r = arb(settings["nonlinear"]["r"])
    r_star = arb(settings["nonlinear"]["r_star"])
    assert 0 < r <= r_star
    collar = collar_bound(c0, settings["omega"], r_star)
    configuration = configuration_bounds(c0, free_coordinates, r_star)
    boundary = boundary_bounds(P, settings["subdivisions"])

    # H2 has squared derivative weights 1,2,1; frame norms are Frobenius.
    gamma0_H2, Gamma_H2 = [upper(sum(
        (row[0]**2 + 2*row[1]**2 + row[2]**2 for row in derivatives),
        arb(0)).sqrt()) for derivatives in
        (boundary["gamma_derivative_L2"], boundary["Gamma_derivative_L2"])]
    normalization = boundary_normalization_bounds(gamma0_H2, Gamma_H2, r)
    dtn = dtn_difference_bounds(configuration["C_c"], collar)
    blocks, vv_terms, mumu_terms = nonlinear_block_bounds(
        gamma0_H2, Gamma_H2, r, configuration["C_c"], normalization, dtn)
    K = nonlinear_lipschitz_bound(
        r, blocks["S_vv_slope"], blocks["S_vmu_slope"], blocks["S_mumu_slope"])
    bounds = {
        "r": r, "r_star": r_star, "omega": collar["omega"],
        "minimum_cap_gap": collar["minimum_cap_gap"],
        "C_1": collar["C_1"], "C_3": collar["C_3"],
        "C_c": configuration["C_c"],
        "gamma0_H2": gamma0_H2, "Gamma_H2": Gamma_H2,
        **normalization, **dtn, **blocks, "K": K,
    }
    return bounds, configuration, vv_terms, mumu_terms


def run_certificate(case):
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    c0, P = load_candidate(FOLDER / f"input_data/{case}_candidate.json")
    bounds, configuration, vv_terms, mumu_terms = compute_nonlinear(
        c0, P, settings["free_coordinates"], settings)
    result = {
        "inputs_sha256": input_hashes(case),
        "settings": settings,
        "minimum_cap_gap_bound_type": "lower",
        "bounds": {name: record(value) for name, value in bounds.items()},
        "C_c_by_order": [record(value) for value in configuration["C_c_by_order"]],
        "alpha_tilde_tensor_bounds": [[record(value) for value in row]
                                for row in configuration["alpha_tilde_tensor_bounds"]],
        "beta_tilde_tensor_bounds": [[record(value) for value in row]
                               for row in configuration["beta_tilde_tensor_bounds"]],
        "S_vv_terms": {name: record(value) for name, value in vv_terms.items()},
        "S_mumu_terms": {name: record(value) for name, value in mumu_terms.items()},
    }
    (FOLDER / f"results/{case}_nonlinear_bounds.json").write_text(
        json.dumps(result, indent=2) + "\n")
    for name in ("r", "r_star", "minimum_cap_gap", "C_c", "C_3", "C_Lambda",
                 "S_vv_slope", "S_vmu_slope", "S_mumu_slope", "K"):
        print(name, bounds[name].str(12))
    return result
