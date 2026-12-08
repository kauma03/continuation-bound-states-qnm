"""Paths of the paper. On the ray (g, σ) = μ (ℓ(ℓ+1), −3): μ = 1 is the black hole, μ = −1 its inverted image.

Forward paths run from a well to the black hole, backward paths (half_turn) from the black hole to a well.
"""
import cmath
import math

from . import radial

SIGMA0 = -3.0


def g0(ell):
    return float(ell*(ell + 1))


def ray(ell, mu):
    return g0(ell)*mu, SIGMA0*mu


def on_ray(ell, mu_of_t):
    """model_at(t, A) for the Regge–Wheeler equation at μ(t) on the ray of multipole ℓ."""
    return lambda t, A: radial.rw(*ray(ell, mu_of_t(t)), A=A)


def concat(*legs):
    n = len(legs)

    def p(t):
        k = min(int(t*n), n - 1)
        return legs[k](t*n - k)
    return p


def mu_of_alpha(a, lam=1.0):
    """Scale α of the coordinate and homotopy λ of Ma, Zhou and Huang → μ = −((λ − 1)α² + λ)/α²."""
    return -((lam - 1)*a*a + lam)/(a*a)


def arc(lam=1.0):
    """The arc λ: α from 0.5 to −i along a straight segment; μ from 1 − 5λ to 1."""
    return lambda t: mu_of_alpha(0.5 + (-1j - 0.5)*t, lam)


def arc_start():
    """From the inverted point μ = −1 (α = 1) to the start of the arc λ = 1 (α = ½), along the real axis."""
    return lambda t: mu_of_alpha(1.0 - 0.5*t)


def deep(R=10.0):
    """μ: −1 → −R, half-turn through Im μ < 0 at |μ| = R, R → 1."""
    return concat(lambda t: -(1 + (R - 1)*t), lambda t: -R*cmath.exp(1j*math.pi*t), lambda t: R - (R - 1)*t)


def half_turn(R):
    """Backward: μ: 1 → R along the real axis, then R e^{−iπt}, ending at the well μ = −R."""
    return concat(lambda t: 1 + (R - 1)*t, lambda t: R*cmath.exp(-1j*math.pi*t))


def darboux_path(R=4.0):
    """(μ, β)(t) from the black hole (1, 1) to the inverted Regge–Wheeler well (−1, −1); legs 1–3 on β² = μ.

    out: μ = R^u, β = √μ;  turn: μ = R e^{−iπu}, β = √R e^{−iπu/2};  back: μ = −R^{1−u}, β = −i R^{(1−u)/2};
    break: μ = −1, β = e^{−iπ(1+u)/2}.

    With an arithmetic A, p(t, A) returns the point in A, with μ = β² exact to its precision on legs 1–3.
    """
    def p(t, A=None):
        if A is not None:
            k = min(int(t*4), 3)
            u = 4*A.c(t) - k
            beta = (A.exp(u*A.log(R)/2) if k == 0 else A.sqrt(R)*A.exp(-1j*A.pi*u/2) if k == 1
                    else -1j*A.exp((1 - u)*A.log(R)/2) if k == 2 else A.exp(-1j*A.pi*(1 + u)/2))
            return (beta**2 if k < 3 else A.c(-1)), beta
        k = min(int(t*4), 3)
        u = 4*t - k
        if k == 0:
            return R**u, math.sqrt(R**u)
        if k == 1:
            return R*cmath.exp(-1j*math.pi*u), math.sqrt(R)*cmath.exp(-0.5j*math.pi*u)
        if k == 2:
            return -R**(1 - u), -1j*R**((1 - u)/2)
        return -1.0, cmath.exp(-0.5j*math.pi*(1 + u))
    return p


def ray_path(R=4.0):
    """(μ, β) = (μ, μ): out to R, half-turn through Im μ < 0, back to −1."""
    def p(t):
        k = min(int(t*3), 2)
        u = 3*t - k
        m = R**u if k == 0 else (R*cmath.exp(-1j*math.pi*u) if k == 1 else -R**(1 - u))
        return m, m
    return p


def on_pair(family, path):
    """model_at(t, A) for one member of the Darboux pair along a path in (μ, β)."""
    return lambda t, A: radial.darboux(*path(t), family=family, A=A)
