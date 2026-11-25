"""Arb enclosures, vector arithmetic, and exact export of numbers of the from integer*2^(integer)."""

import numpy as np
from flint import arb


def upper(x):
    """Return a finite real ball's upper endpoint as an exact Arb number."""
    assert x.is_finite()
    return x.upper()


def norm(v):
    """Euclidean/Frobenius norm ceiling for arrays of Arb or Acb entries."""
    squares = arb(0)
    for value in np.asarray(v, dtype=object).flat:
        assert value.is_finite()
        squares += value.abs_upper() ** 2
    return upper(squares.sqrt())


def cross(a, b):
    """Ordinary bilinear cross product of two three-vectors."""
    assert len(a) == len(b) == 3
    return np.asarray([a[1]*b[2] - a[2]*b[1],
                       a[2]*b[0] - a[0]*b[2],
                       a[0]*b[1] - a[1]*b[0]], dtype=object)


def arb_array(values):
    """Enclose exact decimal strings without passing through binary64."""
    values = np.asarray(values, dtype=object)
    assert all(isinstance(x, str) for x in values.flat)
    result = np.asarray([arb(x) for x in values.flat], dtype=object).reshape(values.shape)
    assert all(x.is_finite() for x in result.flat)
    return result


def record(x):
    """Export exact "dyadic" endpoints of the from integer*2^(integer); 
    the decimal display is not an endpoint."""
    assert x.is_finite()
    low, high = x.lower().man_exp(), x.upper().man_exp()
    return {"lower_dyadic": [str(low[0]), int(low[1])],
            "upper_dyadic": [str(high[0]), int(high[1])],
            "display": x.str(20)}


def endpoint(result, name, side="upper"):
    """Read the exact dyadic endpoint of a recorded bound."""
    mantissa, exponent = result["bounds"][name][f"{side}_dyadic"]
    return arb((int(mantissa), exponent))
