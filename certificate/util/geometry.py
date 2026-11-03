"""Exact circle geometry and the configuration velocities at its base point."""

import numpy as np
from flint import acb, arb, arb_mat

from .arithmetic import cross, norm, upper


def _normalize(v):
    length = sum((x**2 for x in v), arb(0)).sqrt()
    assert length.is_finite() and length > 0
    result = v / length
    assert all(x.is_finite() for x in result)
    return result


def candidate_geometry(points, r, frames):
    """Define c0 by normalizing the saved centre and first-frame seeds.

    The first frame is projected onto the centre's tangent plane before
    normalization; the second is centre cross first frame. Radii are unchanged.
    """
    points, r, frames = (np.asarray(values, dtype=object)
                         for values in (points, r, frames))
    b = len(points)
    assert points.shape == (b, 3) and r.shape == (b,)
    assert frames.shape == (b, 2, 3)
    p = np.asarray([_normalize(v) for v in points], dtype=object)
    e1 = np.asarray([
        _normalize(v - centre * sum(centre * v))
        for centre, v in zip(p, frames[:, 0])
    ], dtype=object)
    e2 = np.asarray([cross(centre, v) for centre, v in zip(p, e1)], dtype=object)
    return {"p": p, "r": r, "e1": e1, "e2": e2}


def mobius_matrix(c0, free_coordinates):
    """eqn:infinitesimal-mobius-on-fixed-parameters: zeta at c0.

    Columns are (u_1,u_2,u_3,w_1,w_2,w_3). Rows are the six fixed
    coordinates in increasing raw-coordinate order, complementary to mu.
    """
    rows = []
    for p, r, e1, e2 in zip(c0["p"], c0["r"], c0["e1"], c0["e2"]):
        rows.extend([
            list(cross(p, e1)) + list(r.cos() * e1),
            list(cross(p, e2)) + list(r.cos() * e2),
            [arb(0)] * 3 + list(-p),
        ])
    fixed_coordinates = [i for i in range(len(rows)) if i not in free_coordinates]
    assert len(free_coordinates) == len(rows) - 6
    assert len(fixed_coordinates) == 6
    return arb_mat([rows[i] for i in fixed_coordinates])


def mobius_transversality_bound(zeta):
    """Certify |zeta z| >= epsilon_2 |z| by bounding ||zeta^{-1}||_F.

    Arb inversion encloses the inverse of the exact matrix. The inverse
    norm is rounded up; epsilon_2 is rounded down. This is a bound at c0.
    """
    zeta_inverse_F = norm(zeta.inv().tolist())
    epsilon_2 = (1 / zeta_inverse_F).lower()
    assert epsilon_2.is_finite() and epsilon_2 > 0
    return {"zeta_inverse_F": zeta_inverse_F, "epsilon_2": epsilon_2}


def configuration_velocities(c0, free_coordinates):
    """Return alpha, beta and ||(alpha,beta)||_infinity / sin(r).

    eqn:normal-velocity-fourier and eqn:tangential-velocity-fourier, at c0:
      3*k:   alpha = -cos(theta), beta = -cos(r_k) sin(theta);
      3*k+1: alpha = -sin(theta), beta =  cos(r_k) cos(theta);
      3*k+2: alpha = -sin(r_k),   beta = 0.
    The corresponding weights are csc(r_k), csc(r_k), 1. Coordinates have
    unit tangent displacement or unit log(tan(r_k/2)) displacement. All other
    circles have zero velocity. Arrays have axes (coordinate,circle,mode),
    with modes -1,0,1. The ordered coordinate list is supplied by the caller.
    """
    r = c0["r"]
    assert all(0 <= i < 3 * len(r) for i in free_coordinates)
    assert len(set(free_coordinates)) == len(free_coordinates)
    shape = (len(free_coordinates), len(r), 3)
    alpha = np.full(shape, acb(0), dtype=object)
    beta = np.full(shape, acb(0), dtype=object)
    weights = np.empty(len(free_coordinates), dtype=object)
    for j, raw in enumerate(free_coordinates):
        k, direction = divmod(raw, 3)
        if direction == 0:
            alpha[j, k, 0] = alpha[j, k, 2] = acb(-arb(1) / 2)
            beta[j, k, 2] = acb(0, r[k].cos() / 2)
            beta[j, k, 0] = beta[j, k, 2].conjugate()
        elif direction == 1:
            alpha[j, k, 2] = acb(0, arb(1) / 2)
            alpha[j, k, 0] = alpha[j, k, 2].conjugate()
            beta[j, k, 0] = beta[j, k, 2] = acb(r[k].cos() / 2)
        else:
            alpha[j, k, 1] = acb(-r[k].sin())
        weights[j] = arb(1) if direction == 2 else upper(1 / r[k].sin())
    return alpha, beta, weights


def scaled_configuration_velocities(c0, free_coordinates):
    """Return tilde_alpha, tilde_beta and their mu derivatives at c0.

    The centre chart is (p+a*e1+b*e2)/sqrt(1+a^2+b^2), the radius chart is
    2*atan(exp(s)*tan(r/2)), and frames follow the shortest spherical rotation.
    Arrays have axes (direction,circle,mode); derivatives have axes
    (velocity direction,differentiating direction,circle,mode). Modes are -1,0,1.

    In this chart the moving-frame components of p_a,p_b have zero first
    derivatives at 0. The frame spin is <(e1)_a,e2>=b/2+O(a^2+b^2) and
    <(e1)_b,e2>=-a/2+O(a^2+b^2). These give the constant mixed derivatives
    of tilde_beta; its remaining derivatives come from cot(r) and csc(r).
    """
    alpha, beta, _ = configuration_velocities(c0, free_coordinates)
    for k, r in enumerate(c0["r"]):
        alpha[:, k] = alpha[:, k] / r.sin()
        beta[:, k] = beta[:, k] / r.sin()
    shape = (len(free_coordinates),) + alpha.shape
    dalpha = np.full(shape, acb(0), dtype=object)
    dbeta = np.full(shape, acb(0), dtype=object)
    for i, raw_i in enumerate(free_coordinates):
        k, direction_i = divmod(raw_i, 3)
        r = c0["r"][k]
        for j, raw_j in enumerate(free_coordinates):
            l, direction_j = divmod(raw_j, 3)
            if l != k:
                continue
            if direction_j == 2:
                if direction_i == 0:
                    dalpha[i, j, k, 0] = dalpha[i, j, k, 2] = acb(
                        r.cos() / (2 * r.sin()))
                    dbeta[i, j, k, 2] = acb(0, -1 / (2 * r.sin()))
                    dbeta[i, j, k, 0] = dbeta[i, j, k, 2].conjugate()
                elif direction_i == 1:
                    dalpha[i, j, k, 2] = acb(0, -r.cos() / (2 * r.sin()))
                    dalpha[i, j, k, 0] = dalpha[i, j, k, 2].conjugate()
                    dbeta[i, j, k, 0] = dbeta[i, j, k, 2] = acb(
                        -1 / (2 * r.sin()))
            elif (direction_i, direction_j) == (0, 1):
                dbeta[i, j, k, 1] = acb(arb(1) / 2)
            elif (direction_i, direction_j) == (1, 0):
                dbeta[i, j, k, 1] = acb(-arb(1) / 2)
    return alpha, beta, dalpha, dbeta
