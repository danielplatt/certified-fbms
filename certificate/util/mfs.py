"""Point-log MFS fields and the explicit Fourier estimates in the appendix.

Source seeds and coefficients are exact decimal data. Sources are their exact
normalizations; the final charge is defined as minus the sum of the free
charges. Arrays of Fourier coefficients use signed modes -N,...,N and dtheta
measure. These routines evaluate a frozen field; they do not fit it.
"""

import json
from pathlib import Path

import numpy as np
from flint import acb, arb

from .arithmetic import arb_array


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


def mfs_fourier_coefficients(c0, field, N):
    """Return Pi_N t and Pi_N R_c0 t from prop:mfs-fourier-coefficients.

    The remainder is formed directly from outside-cap sources, including its
    zero mode. Signed source contributions are summed before taking any norm.
    """
    assert N >= 0
    q, logarithms, caps = source_fourier_factors(c0, field["s"])
    t = np.full((len(c0["r"]), 2*N+1, len(field["a0"])), acb(0), dtype=object)
    Rt = np.full(t.shape, acb(0), dtype=object)
    scale = 1/(4*arb.pi())
    for k in range(len(t)):
        outside = np.flatnonzero(caps != k)
        for j in range(len(field["a0"])):
            t[k, N, j] = acb(field["a0"][j] - scale*sum(
                (a[j]*logarithms[k, l] for l, a in enumerate(field["a"])), arb(0)))
            Rt[k, N, j] = acb(-2*scale*sum((field["a"][l, j] for l in outside), arb(0)))
        powers = [acb(1) for _ in field["s"]]
        for n in range(1, N+1):
            powers = [power*ratio for power, ratio in zip(powers, q[k])]
            for j in range(len(field["a0"])):
                t[k, N+n, j] = scale*sum(
                    (a[j]*power for a, power in zip(field["a"], powers)), acb(0))/n
                Rt[k, N+n, j] = -2*scale*sum(
                    (field["a"][l, j]*powers[l] for l in outside), acb(0))
                t[k, N-n, j] = t[k, N+n, j].conjugate()
                Rt[k, N-n, j] = Rt[k, N+n, j].conjugate()
    assert all(z.is_finite() for z in t.flat) and all(z.is_finite() for z in Rt.flat)
    return {"Pi_N_t": t, "Pi_N_Rt": Rt, "q": q, "caps": caps}
