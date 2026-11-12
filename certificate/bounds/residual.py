"""Compute the residual bound in the manuscript's unscaled Y norm.

All approximation errors below are norm ceilings; z retains its signed Arb
enclosures until the final square sum.

References are manuscript labels.
"""

import json

import numpy as np
from flint import arb, ctx

from certificate.util.appendix_bounds import (
    boundary_projection, collar_bound, dtn_approximation, mfs_tail_bounds,
    normalization_errors,
)
from certificate.util.arithmetic import norm, record, upper
from certificate.util import fourier
from certificate.util.boundary import Gamma_prime_bound
from certificate.util.geometry import (
    configuration_velocities, mobius_matrix, mobius_transversality_bound,
)
from certificate.util.input import FOLDER, input_hashes, load_candidate, load_settings
from certificate.util.mfs import load_mfs, mfs_fourier_coefficients


def compute_residual(c0, P, free_coordinates, field, settings):
    """The residual proof, using the manuscript estimates at each indicated step."""
    M, N = fourier.degree(P), settings["N"]
    assert N >= M

    # cor:decoupled-explicit-bounds; lem:normalization-trace-errors.
    collar = collar_bound(c0, arb(settings["omega"]))
    C_1 = collar["C_1"]
    normalization = normalization_errors(P)
    gamma0_minus_P_H2 = normalization["gamma0_minus_P_H2"]
    gamma0_prime_minus_P_prime_L2 = gamma0_minus_P_H2

    # prop:mfs-fourier-coefficients; prop:mfs-truncation-bounds.
    mfs = mfs_fourier_coefficients(c0, field, N)
    tails = mfs_tail_bounds(field, mfs["q"], mfs["caps"], N)

    # prop:DtN-error. Keep all three terms visible.
    dtn = dtn_approximation(P, gamma0_minus_P_H2, C_1, mfs, tails)
    h_tilde = dtn["h_tilde"]
    Lambda_gamma0_minus_h_tilde_H1 = dtn["error_H1"]

    # prop:boundary-projection and eqn:residual-proof-Gamma-part.
    Gamma_prime_Linf = Gamma_prime_bound(P, settings["subdivisions"])
    projection = boundary_projection(P, h_tilde, normalization, Gamma_prime_Linf)
    Gamma_T_h_tilde_H1 = projection["Gamma_T_H_H1"]
    boundary_error_H1 = upper(
        (1 + Gamma_prime_Linf) * Lambda_gamma0_minus_h_tilde_H1)
    boundary_H1 = upper(Gamma_T_h_tilde_H1 + boundary_error_H1)

    # cor:variation-c-theta and eqn:residual-proof-E-part.
    P_prime = fourier.differentiate(P)
    P_prime_L2, h_tilde_L2 = fourier.Hs_norm(P_prime), fourier.Hs_norm(h_tilde)
    pair_L2 = norm([P_prime_L2, h_tilde_L2])
    pair_error_L2 = norm([gamma0_prime_minus_P_prime_L2,
                          Lambda_gamma0_minus_h_tilde_H1])
    alpha, beta, weights = configuration_velocities(c0, free_coordinates)
    sin_r = np.asarray([r.sin() for r in c0["r"]], dtype=object)
    stress = (fourier.pad(fourier.dot(P_prime, P_prime), 2 * N)
              - fourier.dot(h_tilde, h_tilde))
    mixed = fourier.dot(P_prime, h_tilde)
    z, e = [], []
    for j in range(len(free_coordinates)):
        normal = fourier.integrate(fourier.product(alpha[j], stress))
        tangential = fourier.integrate(fourier.product(beta[j], mixed))
        z.append(sum((normal / 2 - tangential) / sin_r, arb(0)))
        e.append(upper(weights[j]
                       * (pair_L2 * pair_error_L2 + pair_error_L2**2 / 2)))
    configuration = [upper(abs(z_j) + e_j) for z_j, e_j in zip(z, e)]
    configuration_L2 = norm(configuration)
    epsilon = norm([boundary_H1, configuration_L2])

    bounds = {
        "omega": collar["omega"],
        "minimum_cap_gap": collar["minimum_cap_gap"],
        "C_1": C_1,
        "delta": normalization["delta"],
        "gamma0_minus_P_H2": gamma0_minus_P_H2,
        "gamma0_prime_minus_P_prime_L2": gamma0_prime_minus_P_prime_L2,
        "P_minus_Pi_N_f_tilde_L2": dtn["phi_minus_Pi_N_f_tilde_L2"],
        "f_tilde_tail_L2": tails["f_tilde_tail_L2"],
        "P_minus_f_tilde_L2": dtn["phi_minus_f_tilde_L2"],
        "DtN_normalization_H1": dtn["input_error_H1"],
        "DtN_trace_H1": dtn["trace_error_H1"],
        "DtN_tail_H1": dtn["tail_error_H1"],
        "Lambda_gamma0_minus_h_tilde_H1": Lambda_gamma0_minus_h_tilde_H1,
        "Gamma_prime_Linf": Gamma_prime_Linf,
        "inverse_length_Linf": normalization["inverse_length_Linf"],
        "inverse_length_prime_Linf": normalization["inverse_length_prime_Linf"],
        "P_cross_h_tilde_H1": projection["P_cross_H_H1"],
        "Gamma_T_h_tilde_H1": Gamma_T_h_tilde_H1,
        "boundary_error_H1": boundary_error_H1,
        "boundary_H1": boundary_H1,
        "P_prime_L2": P_prime_L2,
        "h_tilde_L2": h_tilde_L2,
        "pair_error_L2": pair_error_L2,
        "configuration_L2": configuration_L2,
        "epsilon": epsilon,
    }
    return bounds, z, e


def run_certificate(case):
    settings = load_settings(case)
    ctx.prec = settings["precision"]
    c0, P = load_candidate(FOLDER / f"input_data/{case}_candidate.json")
    free_coordinates = settings["free_coordinates"]
    zeta = mobius_matrix(c0, free_coordinates)
    transversality = mobius_transversality_bound(zeta)
    # lem:Mobius-transversality, throughout the configuration ball.
    r_star = arb(settings["nonlinear"]["r_star"])
    assert r_star.is_finite() and r_star > 0
    assert transversality["epsilon_2"] > arb(2).sqrt() * r_star
    field = load_mfs(FOLDER / f"input_data/{case}_mfs.json")
    bounds, z, e = compute_residual(c0, P, free_coordinates, field, settings)
    bounds.update(transversality)
    result = {
        "inputs_sha256": input_hashes(case),
        "settings": settings,
        "M": fourier.degree(P),
        "fixed_coordinates": [i for i in range(3 * len(c0["r"]))
                              if i not in free_coordinates],
        "zeta": [[record(value) for value in row] for row in zeta.tolist()],
        "epsilon_2_bound_type": "lower",
        "minimum_cap_gap_bound_type": "lower",
        "bounds": {name: record(value) for name, value in bounds.items()},
        "z": [record(value) for value in z],
        "e": [record(value) for value in e],
    }
    (FOLDER / f"results/{case}_bounds.json").write_text(json.dumps(result, indent=2) + "\n")
    print("epsilon_2 (lower bound)", bounds["epsilon_2"].str(12))
    for name in ("Lambda_gamma0_minus_h_tilde_H1", "Gamma_prime_Linf", "boundary_H1",
                 "configuration_L2", "epsilon"):
        print(name, bounds[name].str(12))
    return result
