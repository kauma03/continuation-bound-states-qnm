"""The agreement of the regularised Wronskian with Leaver's continued fraction (App. A, last paragraph):
the fundamental mode of ℓ = 2 at the physical point at 30 digits, and the fundamental zero at three complex
points (g, σ) = (g₀μ, σ₀μ) of the ray, in double precision.

    python scripts/checks.py                    → data/checks.json
"""
import cmath

import mpmath as mp

from qnmcontinuation import leaver, radial, sheets, store
from qnmcontinuation.arith import MP
from qnmcontinuation.paths import ray
from qnmcontinuation.roots import muller

MUS = [cmath.exp(-0.4j), 0.7*cmath.exp(0.9j), 1.6*cmath.exp(-1.3j)]


def zero_W(g, sigma, s0, A=None, **kw):
    s, info = muller(radial.rw(g, sigma, **({} if A is None else dict(A=A))).W, s0, **kw)
    assert info["converged"]
    return s


def zero_leaver(g, sigma, s0, depth, A=None, **kw):
    F = (lambda z: leaver.cf(cmath.exp(z), g, sigma, depth=depth)) if A is None else \
        (lambda z: leaver.cf(mp.exp(z), g, sigma, depth=depth, A=A))
    s, info = muller(F, s0, **kw)
    assert info["converged"]
    return s


def physical_point():
    A = MP(30)
    g, sigma = ray(2, 1)
    s0 = mp.mpc(sheets.lift(0.3737 - 0.0890j))
    sW = zero_W(g, sigma, s0, A=A, ds=mp.mpf("1e-6"), tol=1e-26)
    sL = zero_leaver(g, sigma, sW, 4000, A=A, ds=mp.mpf("1e-6"), tol=1e-26)
    return dict(omega=str(mp.exp(sW)), leaver=str(mp.exp(sL)), diff=float(abs(mp.exp(sW) - mp.exp(sL))))


def complex_points():
    rows = []
    for mu in MUS:
        g, sigma = ray(2, mu)
        s0 = sheets.lift(0.3737*cmath.sqrt(mu) - 0.0890j*cmath.sqrt(mu))
        sW = zero_W(g, sigma, s0, tol=1e-14)
        sL = zero_leaver(g, sigma, sW, 4000, tol=1e-14)
        rows.append(dict(mu=store.cj(mu), omega=store.cj(cmath.exp(sW)),
                         diff=abs(cmath.exp(sW) - cmath.exp(sL))))
    return rows


if __name__ == "__main__":
    out = dict(physical_point=physical_point(), complex_points=complex_points())
    store.save(out, "checks.json")
    print(f"physical point, 30 digits: |ω_W − ω_Leaver| = {out['physical_point']['diff']:.1e}")
    for r in out["complex_points"]:
        print(f"μ = {complex(*r['mu']):.3f}: ω = {complex(*r['omega']):.6f}, |ω_W − ω_Leaver| = {r['diff']:.1e}")
