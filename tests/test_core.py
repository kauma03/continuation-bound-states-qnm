import cmath

from qnmcontinuation import leaver, radial, sheets
from qnmcontinuation.paths import ray
from qnmcontinuation.roots import muller
from qnmcontinuation.wells import VOLKEL, inverted_bound_state

QNM0 = 0.3736716844180418-0.0889623156889357j


def leaver_zero(g, sigma, s, n=0):
    q, _ = muller(lambda z: leaver.cf(cmath.exp(z), g, sigma, n=n, depth=4000), s)
    return cmath.exp(complex(q))


def test_sheets():
    for w, sheet in ((QNM0, 0), (-QNM0.conjugate(), 0), (2j, 1), (-1j*0.3 + 0.1, -1)):
        assert sheets.sheet_of(sheets.lift(w, sheet)) == sheet
        assert abs(cmath.exp(sheets.lift(w, sheet)) - w) < 1e-15


def test_fundamental_qnm():
    s, info = muller(radial.rw(6, -3).W, sheets.lift(0.37 - 0.09j))
    assert info["converged"]
    assert abs(cmath.exp(s) - QNM0) < 1e-13


def test_leaver_at_complex_couplings():
    g, sigma = ray(2, cmath.exp(-0.4j))
    s, _ = muller(radial.rw(g, sigma).W, sheets.lift(0.35 - 0.1j))
    assert abs(cmath.exp(s) - leaver_zero(g, sigma, s)) < 1e-11


def test_inverted_well():
    for n in (0, 3):
        E = -cmath.exp(2*inverted_bound_state(n)).real
        assert abs(E/VOLKEL[n] - 1) < 5e-4


def test_darboux_pair_isospectral():
    for mu in (1.0, 2.0, -0.5j):
        beta = cmath.sqrt(mu)
        s0 = sheets.lift(QNM0*cmath.sqrt(mu))
        sR, _ = muller(radial.darboux(mu, beta, "rw").W, s0, tol=1e-14)
        sZ, _ = muller(radial.darboux(mu, beta, "z").W, sR, tol=1e-14)
        assert abs(sR - sZ) < 1e-10


def test_darboux_physical_point_is_regge_wheeler():
    s, _ = muller(radial.darboux(1, 1, "rw").W, sheets.lift(0.37 - 0.09j))
    assert abs(cmath.exp(s) - QNM0) < 1e-13
