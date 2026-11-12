"""Certify prop:nonlinear in the manuscript's unscaled X and Y norms.

For N(x)=F(x)-F(0)-Lx, the output K satisfies
    ||N(x)-N(y)||_Y <= K ||x-y||_X,  ||x||_X, ||y||_X <= r.
In particular K already includes the radius r. The derivations below fill
in the telescoping estimates omitted from the manuscript's nonlinear proof.
No saved residual or linear result is an input to this certificate.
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
    """Slopes of the three changing blocks of DF(x), divided by ||x||_X.

    All norms below are upper bounds. For the intermediate quantities write
    g0=||gamma0||_H2, G=||Gamma||_H2, g>=||gamma_v||_H2,
    J>=||D_v gamma_v||_H2, h>=||h_x||_H1, h0>=||h_0||_H1.
    E bounds both normalization differences per ||v||_H2. The slopes d_h
    and d_T bound h_x-h_0 and partial_eta h_x-partial_eta h_0, respectively,
    per ||x||_X (and per |eta| for the latter); T bounds partial_eta h_x.
    These follow by telescoping Lambda_mu gamma_v and
    (partial_eta Lambda_mu)gamma_v, using prop:DtN-differences.

    Set C=4*c_infinity, the H2 x Hj -> Hj multiplication constant (j=1,2).
    Products, contractions and matrix products all obey this same bound
    with Frobenius matrix norms. The reciprocal factors have multiplier
    norm at most two, and their differences from one have multiplier norm
    at most reciprocal_slope*||v||_H2, by prop:boundary-normalization.

    Boundary block, H2 -> H1:
      (D_v gamma_v)^T Lambda_mu((D_v gamma_v)w)
      - (<v,w> Gamma^T h_x + <Gamma w,h_x> v)/(1+|v|^2)^(3/2)
      - <gamma_v,h_x>w/(1+|v|^2)
      + 3<gamma_v,h_x><v,w>v/(1+|v|^2)^2.
    For the first term telescope its two D_v gamma_v factors and Lambda.
    This gives C^2[L(J+G)E+C_Lambda*G*J]. Each of the two cross terms
    costs 2*C^3*G*h. In the potential term, telescope gamma and h first,
    then the reciprocal factor, giving
      2*C^2(E*h+g0*d_h) + reciprocal_slope*C^2*g0*h0.
    The last term costs 6*C^4*g*h*r: it contains four products and two v
    factors; one v supplies ||x||_X and the other is bounded by r.

    Mixed block, Euclidean -> H1:
      (D_v gamma_v-Gamma)^T partial_eta h_x
      + Gamma^T(partial_eta h_x-partial_eta h_0)
    gives C(E*T+G*d_T). Its L2 adjoint gives the same bound for the opposite
    block H2 -> Euclidean, since ||w||_L2 <= ||w||_H2.

    Configuration block, Euclidean -> Euclidean: contract against arbitrary
    unit directions eta and eta1. Its five integral summands contain
      (1/2)partial_eta alpha_tilde_eta1 * |gamma_v'|^2,
      -(1/2)partial_eta alpha_tilde_eta1 * |h_x|^2,
      -partial_eta beta_tilde_eta1 * <gamma_v',h_x>,
      -alpha_tilde_eta1 * <h_x,partial_eta h_x>,
      -beta_tilde_eta1 * <gamma_v',partial_eta h_x>.
    For each, subtract as coefficient difference times the new factors plus
    coefficient at zero times the factor difference. Squares use
    ||f-f0||*(||f||+||f0||); bilinear products use (f-f0)g+f0(g-g0).
    Cauchy--Schwarz bounds the integrals, with ||gamma_v'||_L2 <= g.
    The supremum over both unit directions gives the operator norm directly,
    without a dimension factor. The five contributions are retained below.
    """
    C = normalization["product_constant"]
    E = normalization["normalization_slope"]
    g0, G = gamma0_H2, Gamma_H2
    g, J = normalization["gamma_H2"], normalization["D_v_gamma_H2"]
    L, C_Lambda = dtn["Lambda_H2_to_H1"], dtn["C_Lambda"]
    h, h0 = upper(L*g), upper(L*g0)
    d_h = upper(L*E + C_Lambda*g0)
    T = upper(C_Lambda*g)
    d_T = upper(C_Lambda*E + dtn["dLambda_difference_slope"]*g0)

    vv_terms = {
        "principal": upper(C**2*(L*(J+G)*E + C_Lambda*G*J)),
        "cross": upper(4*C**3*G*h),
        "potential": upper(2*C**2*(E*h+g0*d_h)
                           + normalization["reciprocal_slope"]*C**2*g0*h0),
        "quadratic_v": upper(6*C**4*g*h*r),
    }
    vmu = upper(C*(E*T+G*d_T))
    mumu_terms = {
        "gamma_square": upper(C_c*(g*g + E*(g+g0))/2),
        "h_square": upper(C_c*(h*h + d_h*(h+h0))/2),
        "gamma_h": upper(C_c*(g*h + E*h + g0*d_h)),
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
    """Compute every input to prop:nonlinear from the current candidate."""
    r = arb(settings["nonlinear"]["r"])
    r_star = arb(settings["nonlinear"]["r_star"])
    assert 0 < r <= r_star
    collar = collar_bound(c0, arb(settings["omega"]), r_star)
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
