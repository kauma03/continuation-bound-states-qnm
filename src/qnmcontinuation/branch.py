"""Square-root branch points of a level: two zeros of W collide, W = ∂_s W = 0.

On the ray of multipole ℓ the couplings are written as γ = ℓ(ℓ+1)μ and ε = 1/ℓ(ℓ+1): (g, σ) = (γ, −3γε), so that
ε = 0 is the model V = γ f/r². A branch point is a solution (s, w) of W = ∂_s W = 0 with w = ln(−γ).

    bracket      bisection in ln R on the half-turns; the last radius that loses level n seeds Newton
    newton_fp    Newton in double precision, finite-difference Jacobian
    Refiner      Newton at `dps` digits, five-point stencils
    loop_test    the two zeros near a branch point, followed once around it, must exchange
    split_test   local test: (ζ₊ − ζ₋)² must be linear in the displacement of w, in every direction
"""
import cmath
import math
from fractions import Fraction

import mpmath as mp
import numpy as np

from . import radial
from .arith import FP, MP
from .paths import g0, half_turn, on_ray, ray
from .roots import muller
from .track import DEFAULT, track, track_hybrid
from .wells import classify

H_S = 1e-4


def eps_of(ell):
    """ε = 1/ℓ(ℓ+1) as an exact fraction; ℓ = None is the model, ε = 0."""
    return Fraction(0) if ell is None else Fraction(1, int(g0(ell)))


def _mpf(x):
    return mp.mpf(x.numerator)/x.denominator if isinstance(x, Fraction) else mp.mpf(x)


def newton_fp(eps, s0, w0, tol=1e-11, maxit=40):
    """Newton on (W, W_s) = 0 in double precision, from the seed of the bisection."""
    eps = float(eps)
    W = lambda s, w: radial.rw(-cmath.exp(w), 3*cmath.exp(w)*eps).W(s)

    def F(x):
        s, w = x
        return np.array([W(s, w), (W(s + H_S, w) - W(s - H_S, w))/(2*H_S)])

    x = np.array([s0, w0], dtype=complex)
    for it in range(maxit):
        f = F(x)
        J = np.empty((2, 2), dtype=complex)
        for j in range(2):
            dx = np.zeros(2, dtype=complex)
            dx[j] = 1e-5
            J[:, j] = (F(x + dx) - F(x - dx))/2e-5
        step = np.linalg.solve(J, -f)
        if np.max(abs(step)) > 0.2:
            step *= 0.2/np.max(abs(step))
        x = x + step
        if np.max(abs(step)) < tol:
            break
    return complex(x[0]), complex(x[1]), dict(converged=bool(np.max(abs(step)) < tol), it=it + 1)


class Refiner:
    """Newton on (W, W_s) = 0 at `dps` digits; the stencil step balances truncation against round-off in W_ss."""

    def __init__(self, eps, dps=40):
        self.A = MP(dps)
        self.dps = dps
        # ε must be exact at this precision: a double-precision 1/6 moves the point by 2e-17
        self.eps = _mpf(eps)
        self.h = mp.mpf(10)**(-(dps//5))

    def W(self, s, w):
        mp.mp.dps = self.dps
        gam = -mp.exp(w)
        return radial.rw(gam, -3*gam*self.eps, A=self.A).W(s)

    def stencil(self, s, w):
        h = self.h
        P = {(i, j): self.W(s + i*h, w + j*h) for i, j in
             [(0, 0), (1, 0), (-1, 0), (2, 0), (-2, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]}
        W0 = P[0, 0]
        Ws = (8*(P[1, 0] - P[-1, 0]) - (P[2, 0] - P[-2, 0]))/(12*h)
        Wss = (16*(P[1, 0] + P[-1, 0]) - (P[2, 0] + P[-2, 0]) - 30*W0)/(12*h*h)
        Ww = (P[1, 1] + P[-1, 1] - P[1, -1] - P[-1, -1])/(4*h)
        Wsw = (P[1, 1] - P[-1, 1] - P[1, -1] + P[-1, -1])/(4*h*h)
        return W0, Ws, Wss, Ww, Wsw

    def newton(self, s, w, maxit=30, maxstep=0.2):
        mp.mp.dps = self.dps
        s, w = mp.mpc(s), mp.mpc(w)
        tol = mp.mpf(10)**(-(self.dps//2))
        steps = []
        for it in range(maxit):
            W0, Ws, Wss, Ww, Wsw = self.stencil(s, w)
            det = Ws*Wsw - Ww*Wss
            ds = (-W0*Wsw + Ww*Ws)/det
            dw = (-Ws*Ws + W0*Wss)/det
            m = max(abs(ds), abs(dw))
            if m > maxstep:
                ds, dw = ds*maxstep/m, dw*maxstep/m
            s, w = s + ds, w + dw
            steps.append(float(m))
            if m < tol:
                break
        W0, Ws, Wss, Ww, _ = self.stencil(s, w)
        scale = abs(self.W(s + mp.mpf("0.1"), w))
        return s, w, dict(it=it + 1, converged=bool(steps[-1] < tol), res_W=float(abs(W0)/scale),
                          res_Ws=float(abs(Ws)/scale), a=Wss/2, Ww=Ww)


def start_zero(ell, n, qnms):
    """Start of the backward half-turn: mirror QNM n; for ℓ = 2, n = 8 is the special frequency −2i on θ = 3π/2."""
    if ell == 2 and n == 8:
        return complex(math.log(2), 1.5*math.pi)
    return qnms[n]


def run_backward(ell, n, mu, qnms, T1=0.1):
    """Follow the zero that starts at mirror QNM n along μ(t) from μ(0) = 1 to the real well μ(1) and classify its end."""
    model_at = on_ray(ell, mu)
    s0 = start_zero(ell, n, qnms)
    if ell == 2 and n == 8:
        # −2i and its neighbouring zero start 0.008 apart in s: a tight guard keeps them apart until they separate
        first = track(lambda t, A: model_at(T1*t, A), s0, **dict(DEFAULT, dmax=0.001, hmax=0.002, tmax=400))
        rest = track_hybrid(lambda t, A: model_at(T1 + (1 - T1)*t, A), complex(*first["points"][-1]["s"]))
        for p in first["points"]:
            p["t"] *= T1
        for p in rest["points"]:
            p["t"] = T1 + (1 - T1)*p["t"]
        log = dict(rest, points=first["points"] + rest["points"][1:],
                   status=first["status"] if first["status"] != "done" else rest["status"])
    else:
        log = track_hybrid(model_at, s0)
    s = complex(*log["points"][-1]["s"])
    kind, k = classify(s, *ray(ell, mu(1.0))) if log["status"] == "done" else (log["status"], None)
    return dict(carried=kind == "bound" and k == n, kind=kind, k=k, log=log, mu=mu)


def run_half_turn(ell, n, R, qnms):
    return run_backward(ell, n, half_turn(R), qnms)


def bracket(ell, n, qnms, R_guess, tol=2e-3):
    """Bisection in ln R between a half-turn that loses level n and one that carries it; seed of the branch point."""
    hist = []

    def run(R):
        r = run_half_turn(ell, n, R, qnms)
        hist.append(dict(R=R, carried=r["carried"], kind=r["kind"], k=r["k"]))
        return r

    Rf, Rb = R_guess/1.5, R_guess*1.5
    rf = run(Rf)
    while rf["carried"]:
        Rf /= 2
        rf = run(Rf)
    rb = run(Rb)
    while not rb["carried"]:
        Rb *= 2
        rb = run(Rb)
    while abs(math.log(Rb/Rf)) > tol:
        R = math.sqrt(Rf*Rb)
        r = run(R)
        if r["carried"]:
            Rb = R
        else:
            Rf, rf = R, r
    # near a square-root point the zero moves as |μ − μ_c|^{−1/2}: its fastest step marks the closest passage
    t = np.array([p["t"] for p in rf["log"]["points"]])
    s = np.array([complex(*p["s"]) for p in rf["log"]["points"]])
    m = np.array([rf["mu"](x) for x in t])
    j = int(np.argmax(np.abs(np.diff(s))/np.maximum(np.abs(np.diff(m)), 1e-14)))
    seed_s, seed_mu = (s[j] + s[j + 1])/2, (m[j] + m[j + 1])/2
    return dict(R_lost=Rf, R_carried=Rb, hist=hist, seed_s=complex(seed_s), seed_w=cmath.log(-seed_mu*g0(ell)))


def loop_test(eps, s, w, a, Ww, A=FP, r=0.005, hmax=0.002):
    """Follow the two zeros near (s, w) once around |w' − w| = r; True if they exchange, None if not decided."""
    sc, wc, eps = complex(s), complex(w), float(eps)
    gam = lambda t: -cmath.exp(wc + r*cmath.exp(2j*math.pi*t))
    model_at = lambda t, B: radial.rw(gam(t), -3*gam(t)*eps, A=B)
    d = complex(mp.sqrt(-Ww*r/a))
    W0 = model_at(0.0, FP).W
    starts = [complex(muller(W0, sc + sg*d, ds=abs(d)/20)[0]) for sg in (1, -1)]
    sep = abs(starts[0] - starts[1])
    if sep < 1e-8:
        return None
    opts = dict(DEFAULT, dmax=0.1*sep, hmax=hmax, tmax=3600, wmin=1e-14, wmax=80.0)
    logs = [track(model_at, z, A=A, **opts) for z in starts]
    if any(lg["status"] != "done" for lg in logs):
        return None
    ends = [complex(*lg["points"][-1]["s"]) for lg in logs]
    tol = 1e-6*sep + 1e-9
    return bool(abs(ends[0] - starts[1]) < tol and abs(ends[1] - starts[0]) < tol)


def split_test(eps, s, w, a, Ww, dps=40, delta="1e-8"):
    """At w + δe^{iφ}, φ = 0, π/2, π, 3π/2: the spread of (ζ₊ − ζ₋)²/(δe^{iφ}) relative to its mean (zero for a
    square root)."""
    P = Refiner(eps, dps)
    d = mp.mpf(delta)
    ratios = []
    for k in range(4):
        dw = d*mp.expj(k*mp.pi/2)
        r = mp.sqrt(-Ww*dw/a)
        F = lambda z: P.W(z, w + dw)
        zp = mp.findroot(F, s + r, tol=mp.mpf(10)**(-30))
        zm = mp.findroot(F, s - r, tol=mp.mpf(10)**(-30))
        ratios.append((zp - zm)**2/dw)
    mean = sum(ratios)/4
    return float(max(abs(x - mean) for x in ratios)/abs(mean))


def extrapolate(prev):
    """Quadratic through three consecutive levels, evaluated at the next."""
    a, b, c = prev
    return a - 3*b + 3*c
