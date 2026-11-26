"""MFS fields and explicit Fourier estimates.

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
    """Construct an MFS field from saved source vectors and coefficients.

    Args:
        data: Dictionary containing three arrays of exact decimal strings:
            source_seeds: Nonzero source vectors, shape (n_sources, 3),
                with n_sources >= 2.
            constant: Constant term, shape (dimension,), where dimension
                is the number of components of the field.
            free_charges: Charges of the first n_sources-1 sources,
                shape (n_sources-1, dimension).

    Returns:
        A dictionary of NumPy arrays with Arb entries enclosing the field data:
        s: Source vectors normalised to unit length, shape (n_sources, 3).
        a0: The supplied constant term, shape (dimension,).
        a: All charges, shape (n_sources, dimension). The final charge is
            minus the sum of the free charges, so the exact total charge is zero.

    See eqn:mfs-field.
    """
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
    """Read a frozen trial."""
    return mfs_from_data(json.loads(Path(path).read_text()))


def verify_source_placement(c0, s):
    """Return the containing cap for every source, proving strict membership.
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
    """Compute q from eqn:mfs-fourier-ratios and the logarithmic constant factors
    from the zero-mode formula in prop:mfs-fourier-coefficients.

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
    """Construct Fourier coefficient matrices for one boundary circle.

    Args:
        q: Acb ratios for this circle, shape (n_sources,).
        logarithms: Arb logarithmic factors for its zero Fourier coefficient,
            shape (n_sources,).
        outside: Boolean array, shape (n_sources,), true for sources outside
            this circle's cap.
        N: Largest Fourier mode to compute, a non-negative integer.

    Returns:
        Tuple (trace, remainder) of acb_mat matrices, each of shape
        (N+1, n_sources+1). Rows correspond to modes 0,...,N; columns multiply
        the constant term a0 followed by the source charges.
        For a field with zero total charge, multiplying these matrices by
        the coefficient matrix of shape (n_sources+1, dimension) encloses
        the Fourier coefficients of its trace f_tilde and of
        (Lambda_c-Lambda_dec)f_tilde, respectively. Here Lambda_c is the
        rescaled DtN operator and Lambda_dec multiplies mode n by |n|.
        The remainder are the finitely many Fourier coefficients of this
        difference, not an infinite Fourier tail.

    See prop:mfs-fourier-coefficients.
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
    """Enclose Fourier coefficients of an MFS trace and its DtN remainder.

    Process one boundary's Fourier coefficient matrices at a time.

    Args:
        field: Dictionary with Arb arrays a0, the constant term of shape
            (dimension,), and a, the charges of shape (n_sources, dimension).
            The underlying exact charges must sum to zero.
        q: Acb ratios, shape (n_caps, n_sources), from source_fourier_factors.
        logarithms: Arb logarithmic factors for the zero Fourier coefficients,
            shape (n_caps, n_sources), from source_fourier_factors.
        caps: Integer array of shape (n_sources,), giving the zero-based
            index of the containing cap for each source.
        N: Largest Fourier mode to compute, a non-negative integer.

    Returns:
        A dictionary containing Pi_N_f_tilde and Pi_N_DtN_difference_f_tilde,
        NumPy arrays with Acb entries and shape (n_caps, 2*N+1, dimension).
        Their axes are (circle, mode, component), with modes ordered
        -N,...,N. They enclose the Fourier coefficients of the trace f_tilde
        and of (Lambda_c-Lambda_dec)f_tilde, respectively, where Lambda_c
        is the rescaled DtN operator and Lambda_dec multiplies mode n by |n|.
        Negative modes are obtained by conjugation. The dictionary also
        contains the input arrays q and caps unchanged.
    """
    assert N >= 0
    coefficients = acb_mat(np.vstack((field["a0"], field["a"])).tolist())
    shape = (len(q), 2*N+1, len(field["a0"]))
    Pi_N_f_tilde, Pi_N_DtN_difference_f_tilde = (
        np.empty(shape, dtype=object), np.empty(shape, dtype=object))
    for k in range(len(q)):
        trace, remainder = fourier_kernels(q[k], logarithms[k], caps != k, N)
        for polynomial, values in (
                (Pi_N_f_tilde, trace*coefficients),
                (Pi_N_DtN_difference_f_tilde, remainder*coefficients)):
            for n in range(N+1):
                for j in range(shape[2]):
                    polynomial[k, N+n, j] = values[n, j]
                    polynomial[k, N-n, j] = values[n, j].conjugate()
    assert (all(z.is_finite() for z in Pi_N_f_tilde.flat)
            and all(z.is_finite() for z in Pi_N_DtN_difference_f_tilde.flat))
    return {"Pi_N_f_tilde": Pi_N_f_tilde,
            "Pi_N_DtN_difference_f_tilde": Pi_N_DtN_difference_f_tilde,
            "q": q, "caps": caps}


def mfs_fourier_coefficients(c0, field, N):
    """Enclose the frozen field's trace and remainder up to mode N."""
    q, logarithms, caps = source_fourier_factors(c0, field["s"])
    return evaluate_mfs(field, q, logarithms, caps, N)


def tail_weights(q, caps, N):
    """Compute weights for norm bounds on the infinite Fourier tails |n| > N.

    Args:
        q: Acb ratios from source_fourier_factors, shape (n_caps, n_sources).
        caps: Integer array from source_fourier_factors, shape (n_sources,),
            giving the zero-based containing-cap index of each source.
        N: Largest retained Fourier mode, a non-negative integer.

    Returns:
        Tuple (trace, remainder) of non-negative arb_mat weights, each of
        shape (n_caps, n_sources). For an MFS field with zero total charge
        and boundary trace f_tilde, these give bounds for the L2 tail of
        f_tilde and the H1 tail of (Lambda_c-Lambda_dec)f_tilde, respectively.
        Here Lambda_c is the rescaled DtN operator and Lambda_dec multiplies
        mode n by |n|. Both tails include all positive and negative modes
        with |n| > N.
        Entry (k, l) multiplies the Euclidean norm of source l's charge in
        the bound for circle k. Remainder weights vanish for sources inside
        cap k. Pass these weights to tail_bounds to combine the source
        contributions into global bounds for a field. The weights can be
        reused for different charges with the same q, caps and N.

    See prop:mfs-truncation-bounds.
    """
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
    """Bound infinite Fourier tails by combining source weights and charge norms.

    Sum the weighted Euclidean charge norms over sources, then take the
    Euclidean norm of the resulting bounds across boundary circles.

    Args:
        field: MFS dictionary with an Arb charge array a of shape
            (n_sources, dimension). The underlying exact charges must sum
            to zero.
        weights: Tuple (trace, remainder) returned by tail_weights for the
            same domain, source positions and source ordering. Both are
            arb_mat matrices of shape (n_caps, n_sources); their cutoff N
            determines the omitted modes |n| > N.

    Returns:
        A dictionary of scalar Arb upper bounds:
        f_tilde_tail_L2: L2 norm bound for the infinite tail of the boundary
            trace f_tilde.
        DtN_difference_f_tilde_tail_H1: H1 norm bound for the infinite tail
            of (Lambda_c-Lambda_dec)f_tilde, where Lambda_c is the rescaled
            DtN operator and Lambda_dec multiplies mode n by |n|.
        Both bounds include all modes |n| > N and all boundary circles.
    """
    strengths = arb_mat(len(field["a"]), 1, [norm(a) for a in field["a"]])
    return {name: norm((matrix*strengths).entries())
            for name, matrix in zip(
                ("f_tilde_tail_L2", "DtN_difference_f_tilde_tail_H1"), weights)}
