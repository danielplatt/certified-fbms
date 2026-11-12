"""Check MFS coefficients against point-log fields and their normal derivatives."""

import numpy as np
import pytest
from flint import acb, arb, ctx

from certificate.util import fourier
from certificate.util.appendix_bounds import mfs_tail_bounds
from certificate.util.arithmetic import arb_array
from certificate.util.fit_mfs import MFSFitter
from certificate.util.geometry import candidate_geometry
from certificate.util.mfs import mfs_fourier_coefficients, mfs_from_data


@pytest.fixture(autouse=True)
def precision():
    with ctx.workprec(160):
        yield


@pytest.fixture
def geometry():
    return candidate_geometry(
        arb_array([["0", "0", "1"], ["0", "0", "-1"]]),
        arb_array([".6", ".5"]),
        arb_array([[["1", "0", "0"], ["0", "1", "0"]],
                   [["1", "0", "0"], ["0", "-1", "0"]]]))


@pytest.fixture
def field():
    return mfs_from_data({
        "source_seeds": [[".1", ".15", "1"], ["-.15", ".08", "1"],
                         [".1", "-.1", "-1"]],
        "constant": [".25", "-.125"], "free_charges": [["1", ".2"], ["-.3", ".7"]],
    })


@pytest.mark.parametrize("N", [0, 6])
def test_coefficients_match_point_log_field_and_conormal(geometry, field, N):
    theta = 2*np.pi*np.arange(512)/512
    sources, charges, constant = (np.asarray(field[key], dtype=float)
                                  for key in ("s", "a", "a0"))
    actual = mfs_fourier_coefficients(geometry, field, N)
    modes = np.arange(-N, N+1)
    for k in range(2):
        p, e1, e2 = (np.asarray(geometry[key][k], dtype=float) for key in ("p", "e1", "e2"))
        r = float(geometry["r"][k])
        tangent = np.cos(theta)[:, None]*e1+np.sin(theta)[:, None]*e2
        points = np.cos(r)*p+np.sin(r)*tangent
        radial = -np.sin(r)*p+np.cos(r)*tangent
        distances = 1-points@sources.T
        trace = constant-np.log(distances)@charges/(4*np.pi)
        flux = -np.sin(r)*(radial@sources.T/distances)@charges/(4*np.pi)
        trace_coefficients = np.fft.fft(trace, axis=0)[modes % len(theta)]/len(theta)
        remainder = np.fft.fft(flux, axis=0)[modes % len(theta)]/len(theta)
        remainder -= abs(modes[:, None])*trace_coefficients
        for key, expected in (("Pi_N_f_tilde", trace_coefficients),
                              ("Pi_N_DtN_difference_f_tilde", remainder)):
            np.testing.assert_allclose(np.asarray(actual[key][k], dtype=complex),
                                       expected, atol=2e-15, rtol=2e-13)


def test_equal_sources_cancel_before_norms(geometry):
    field = mfs_from_data({"source_seeds": [[".1", ".2", "1"]]*2,
                           "constant": ["0", "0"], "free_charges": [["3", "-4"]]})
    result = mfs_fourier_coefficients(geometry, field, 5)
    for key in ("Pi_N_f_tilde", "Pi_N_DtN_difference_f_tilde"):
        assert all(z.contains(0) and z.abs_upper() < arb("1e-40") for z in result[key].flat)


def test_negative_cutoff_is_rejected(geometry, field):
    with pytest.raises(AssertionError):
        mfs_fourier_coefficients(geometry, field, -1)


@pytest.mark.parametrize("N", [0, 3, 7])
def test_tail_bounds_dominate_discarded_fourier_modes(geometry, field, N):
    full = mfs_fourier_coefficients(geometry, field, 40)
    bounds = mfs_tail_bounds(field, full["q"], full["caps"], N)
    for key, name, order in (
            ("Pi_N_f_tilde", "f_tilde_tail_L2", 0),
            ("Pi_N_DtN_difference_f_tilde", "DtN_difference_f_tilde_tail_H1", 1)):
        tail = full[key].copy()
        tail[:, 40-N:40+N+1] = acb(0)
        assert 0 < fourier.Hs_norm(tail, order) < bounds[name]


def test_remainder_tail_matches_geometric_series():
    # The first source has no positive modes; only the outside source remains.
    field = {"a": arb_array([["3", "4"], ["-3", "-4"]])}
    q = np.asarray([[acb(0), acb(arb(1)/2)]], dtype=object)
    bounds = mfs_tail_bounds(field, q, np.asarray([0, 1]), 2)
    trace_squared, remainder_squared = arb(0), arb(0)
    for n in range(3, 100):
        trace_squared += arb(25)/(4*arb.pi()*n*n)*arb(4)**(-n)
        remainder_squared += arb(25)/arb.pi()*(1+n*n)*arb(4)**(-n)
    assert trace_squared.sqrt() < bounds["f_tilde_tail_L2"]
    assert abs(remainder_squared.sqrt()-bounds["DtN_difference_f_tilde_tail_H1"]) < arb("1e-40")


def test_fitter_agrees_with_frozen_field_and_interpolates(geometry):
    fitter = MFSFitter(geometry, 2, ".25", 5)
    real = arb_array(np.arange(20).reshape(2, 5, 2).astype(str))/10
    target = fourier.from_real_coefficients(real)
    for phi in (target, -target):
        field, fitted = fitter.fit(phi)
        frozen = mfs_fourier_coefficients(geometry, field, 5)
        assert all(value.is_exact() for value in field["a0"])
        assert all(value.is_exact() for value in field["a"][:-1].flat)
        for j in range(2):
            assert sum(field["a"][:, j], arb(0)).contains(0)
        assert fourier.Hs_norm(fourier.truncate(fitted["Pi_N_f_tilde"], 2)-phi) < arb("1e-35")
        for key in ("Pi_N_f_tilde", "Pi_N_DtN_difference_f_tilde"):
            assert all(a.overlaps(b) for a, b in zip(fitted[key].flat, frozen[key].flat))
        fresh = mfs_tail_bounds(field, frozen["q"], frozen["caps"], 5)
        for key, value in fitter.tail_bounds(field).items():
            assert abs(value-fresh[key]) < arb("1e-35")


@pytest.mark.parametrize("source", [["1", "0", "0"], ["0", "0", "0"]])
def test_invalid_sources_are_rejected(geometry, source):
    with pytest.raises(AssertionError):
        field = mfs_from_data({"source_seeds": [source]*2,
                               "constant": ["0"], "free_charges": [["1"]]})
        mfs_fourier_coefficients(geometry, field, 0)


@pytest.mark.parametrize("ratio", [acb(1), acb("nan")])
def test_invalid_tail_ratios_are_rejected(ratio):
    with pytest.raises(AssertionError):
        mfs_tail_bounds({"a": arb_array([["1"]])}, np.asarray([[ratio]], dtype=object),
                        np.asarray([0]), 0)
