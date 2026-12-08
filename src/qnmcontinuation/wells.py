"""Bound states of the inverted wells: seeds from the literature, the ladder of a real well, end-point classification."""
import cmath
import math

import numpy as np

from . import radial
from .paths import ray
from .roots import muller

VOLKEL = [9.741e-02, 2.677e-02, 4.474e-03, 4.728e-04, 3.897e-05, 2.940e-06, 2.161e-07, 1.577e-08, 1.149e-09,
          8.361e-11]
"""|E_n| of the inverted Regge–Wheeler well, ℓ = 2, n = 0–9 (Völkel 2025)."""

SHAHZAD_VOLKEL = {
    "rw": [-9.74078306e-02, -2.67681591e-02, -4.47439568e-03, -4.72771021e-04, -3.89683675e-05, -2.93973435e-06],
    "z": [-9.74141976e-02, -2.67580181e-02, -4.47403435e-03, -4.72894176e-04, -3.89843376e-05, -2.94107616e-06]}
"""E_n of the inverted Regge–Wheeler and Zerilli wells, ℓ = 2 (Shahzad and Völkel 2026, Table I)."""


def inverted_bound_state(n):
    """Bound state n of the inverted ℓ = 2 well, μ = −1, as a lifted s on θ = π/2."""
    eta = math.sqrt(VOLKEL[min(n, 9)])*math.exp(-1.31*max(n - 9, 0))
    s, _ = muller(radial.rw(*ray(2, -1.0)).W, complex(math.log(eta), math.pi/2), ds=1e-6)
    return complex(s)


def ladder(g, sigma, umin, du=0.01):
    """Bound states η (ω = iη) of the real well at (g, σ), deepest first, down to ln η = umin.

    On θ = π/2 with real couplings W is real: its sign changes on a grid in u = ln η are polished by Muller.
    """
    m = radial.rw(g, sigma)
    r = 2 + np.geomspace(1e-3, 400, 6000)
    umax = 0.5*math.log(-min((1 - 2/r)*(g/r**2 + 2*sigma/r**3))) + 1e-3
    F = lambda u: m.W(complex(u, math.pi/2)).real
    roots, u, fprev = [], umax, F(umax)
    while u > umin:
        un = u - du
        fn = F(un)
        if fprev*fn < 0:
            s, _ = muller(m.W, complex(u - du/2, math.pi/2), ds=du/4)
            roots.append(math.exp(complex(s).real))
        u, fprev = un, fn
    return roots


def classify(s_end, g, sigma, tol=1e-6):
    """('bound', k) for bound state k of the real well at (g, σ); ('fixed_pole', k) on ω = −ik/4; else ('other', sheet)."""
    s = complex(s_end)
    w = cmath.exp(s)
    k = round((4j*w).real)
    if k >= 1 and abs(w + 0.25j*k) < 1e-8:
        return "fixed_pole", k
    if abs(s.imag - math.pi/2) < 1e-6 and abs(complex(g).imag) < 1e-9 and abs(complex(sigma).imag) < 1e-9:
        eta = math.exp(s.real)
        for k, e in enumerate(ladder(complex(g).real, complex(sigma).real, s.real - 0.3)):
            if abs(e - eta) < tol*eta:
                return "bound", k
        return "unmatched", None
    return "other", math.floor((s.imag + math.pi/2)/(2*math.pi))


def pair_bound_states(family, nmax=7, mu=-1.0, beta=-1.0):
    """κ_n (ω = iκ) of the real well V_family(μ, β) of the Darboux pair, n = 0..nmax."""
    mod = radial.darboux(mu, beta, family)
    ks = []
    for n in range(nmax + 1):
        k0 = math.sqrt(-SHAHZAD_VOLKEL[family][n]) if n < 6 else ks[-1]**2/ks[-2]
        s, _ = muller(mod.W, complex(math.log(k0), math.pi/2), tol=1e-14)
        ks.append(cmath.exp(s).imag)
    return ks

