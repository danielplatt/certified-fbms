"""Point-log MFS fields and the explicit Fourier estimates in the appendix.

Source seeds and coefficients are exact decimal data. Sources are their exact
normalizations; the final charge is defined as minus the sum of the free
charges. Arrays of Fourier coefficients use signed modes -N,...,N and dtheta
measure. These routines evaluate a frozen field; they do not fit it.
"""

import json
from pathlib import Path

import numpy as np
from flint import acb, acb_mat, arb, arb_mat

from .arithmetic import arb_array, norm, upper


def mfs_from_data(data):
    """Construct the exact field in eqn:mfs-field from its three JSON arrays."""
    s = arb_array(data["source_seeds"])
    a0 = arb_array(data["constant"])
    free = arb_array(data["free_charges"])
    assert s.ndim == 2 and s.shape[1] == 3 and len(s) >= 2
    assert a0.ndim == 1 and free.shape == (len(s)-1, len(a0))
    s = np.asarray([v / sum((x*x for x in v), arb(0)).sqrt() for v in s], dtype=object)
    assert all(x.is_finite() for x in s.flat)
    last = [-sum((v[j] for v in free), arb(0)) for j in range(len(a0))]
    return {"s": s, "a0": a0, "a": np.vstack((free, last))}


def load_mfs(path):
    """Read a frozen trial; placement is checked against the current domain."""
    return mfs_from_data(json.loads(Path(path).read_text()))


def verify_source_placement(c0, s):
    """Return the containing cap for every source, proving strict membership.

    The domain caps are disjoint. Successful evaluation on their boundaries
    alone would not establish the harmonicity required by the DtN estimate.
    """
    assert s.ndim == 2 and s.shape[1] == 3
    caps = []
    for source in s:
        inside = [k for k, (p, r) in enumerate(zip(c0["p"], c0["r"]))
                  if sum(p*source, arb(0)) > r.cos()]
        assert len(inside) == 1
        caps.append(inside[0])
    return np.asarray(caps, dtype=int)


def source_fourier_factors(c0, s):
    """Compute q and the logarithmic constant factors in eqn:mfs-fourier-ratios.

    Inputs are exact normalized sources, as constructed by mfs_from_data.
    Strict cap membership determines the sign of p_k.s_l-cos(r_k).
    """
    caps = verify_source_placement(c0, s)
    q = np.empty((len(c0["r"]), len(s)), dtype=object)
    logarithms = np.empty(q.shape, dtype=object)
    for k, (p, r, e1, e2) in enumerate(zip(c0["p"], c0["r"], c0["e1"], c0["e2"])):
        cosine, sine = r.cos(), r.sin()
        for l, source in enumerate(s):
            projection = sum(p*source, arb(0))
            signed_distance = projection-cosine
            sign = 1 if caps[l] == k else -1
            assert sign*signed_distance > 0
            denominator = 1-cosine*projection+sign*signed_distance
            q[k, l] = acb(sine*sum(e1*source, arb(0)),
                          -sine*sum(e2*source, arb(0))) / denominator
            logarithms[k, l] = (denominator/2).log()
            assert q[k, l].is_finite() and logarithms[k, l].is_finite()
            assert q[k, l].abs_upper() < 1
    return q, logarithms, caps


def fourier_kernels(q, logarithms, outside, N):
    """One boundary's positive modes from prop:mfs-fourier-coefficients.

    Column zero multiplies the constant; the remaining columns multiply the
    charges. The remainder uses only outside-cap sources, including mode zero.
    """
    assert N >= 0
    trace, remainder = acb_mat(N+1, len(q)+1), acb_mat(N+1, len(q)+1)
    scale = 1/(4*arb.pi())
    trace[0, 0] = 1
    for l, ratio in enumerate(q):
        trace[0, l+1] = -scale*logarithms[l]
        if outside[l]:
            remainder[0, l+1] = -2*scale
        power = acb(1)
        for n in range(1, N+1):
            power *= ratio
            trace[n, l+1] = scale*power/n
            if outside[l]:
                remainder[n, l+1] = -2*scale*power
    return trace, remainder


def evaluate_mfs(field, q, logarithms, caps, N):
    """Sum signed charges with one boundary's kernels in memory at a time."""
    assert N >= 0
    coefficients = acb_mat(np.vstack((field["a0"], field["a"])).tolist())
    shape = (len(q), 2*N+1, len(field["a0"]))
    t, Rt = np.empty(shape, dtype=object), np.empty(shape, dtype=object)
    for k in range(len(q)):
        trace, remainder = fourier_kernels(q[k], logarithms[k], caps != k, N)
        for polynomial, values in ((t, trace*coefficients), (Rt, remainder*coefficients)):
            for n in range(N+1):
                for j in range(shape[2]):
                    polynomial[k, N+n, j] = values[n, j]
                    polynomial[k, N-n, j] = values[n, j].conjugate()
    assert all(z.is_finite() for z in t.flat) and all(z.is_finite() for z in Rt.flat)
    return {"Pi_N_t": t, "Pi_N_Rt": Rt, "q": q, "caps": caps}


def mfs_fourier_coefficients(c0, field, N):
    """Enclose the frozen field's trace and remainder through mode N."""
    q, logarithms, caps = source_fourier_factors(c0, field["s"])
    return evaluate_mfs(field, q, logarithms, caps, N)


def tail_weights(q, caps, N):
    """Source-dependent factors in prop:I-Pi-t-bound."""
    assert N >= 0 and q.shape[1] == len(caps)
    trace, remainder = arb_mat(*q.shape), arb_mat(*q.shape)
    m, root_pi = N+1, arb.pi().sqrt()
    for k, row in enumerate(q):
        for l, ratio in enumerate(row):
            assert ratio.is_finite()
            rho = ratio.abs_upper()
            assert rho < 1
            z, power = rho*rho, rho**m
            trace[k, l] = upper(power/(2*root_pi*m*(1-z).sqrt()))
            if caps[l] != k:
                series = (1+m*m)/(1-z)+2*m*z/(1-z)**2+z*(1+z)/(1-z)**3
                remainder[k, l] = upper(power*series.sqrt()/root_pi)
    return trace, remainder


def tail_bounds(field, weights):
    """Sum nonnegative charge norms, then square-sum the boundary bounds."""
    strengths = arb_mat(len(field["a"]), 1, [norm(a) for a in field["a"]])
    return {name: norm((matrix*strengths).entries())
            for name, matrix in zip(("t_tail_L2", "Rt_tail_H1"), weights)}
