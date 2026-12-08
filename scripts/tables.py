"""The numbers of Secs. V–VI from data/branch_points: the radii R*_n = |μ_c|, the constants c_ℓ of the law
R*_n ≃ c_ℓ (n + ½)² and their ratio to q_ℓ (Fig. 6(b)), the constants C and ε* of the model V = γ f/r²
(Eqs. (qmodel), (Cinf)), and where the paths cross the line of branch points (Tables I and II).

    python scripts/tables.py
"""
import itertools

import mpmath as mp
import numpy as np

from qnmcontinuation import paths, store
from qnmcontinuation.paths import g0


def points(ell):
    label = "model" if ell is None else f"l{ell}"
    out = {}
    for f in sorted((store.DATA/"branch_points"/label).glob("n*.json")):
        d = store.load(f"branch_points/{label}/{f.name}")
        s, w = store.from_cs(d["s"]), store.from_cs(d["w"])
        gam = complex(-mp.exp(w))
        out[d["n"]] = dict(gamma=gam, mu=gam/(g0(ell) if ell else 1), theta=float(s.imag/mp.pi))
    return out


def extrapolate(ns, vals, powers, nmin):
    sel = [(n, v) for n, v in zip(ns, vals) if n >= nmin]
    x = np.array([n + 0.5 for n, _ in sel])
    M = np.column_stack([np.ones_like(x)] + [x**(-p) for p in powers])
    c, *_ = np.linalg.lstsq(M, np.array([v for _, v in sel]), rcond=None)
    return c[0]


def law(pts, scale, nmin_list=(3, 4, 5, 6), nmax=None):
    """c∞ and arg∞/π of |γ_c|/scale/(n + ½)²: central value from powers (2, 4) at the largest n_min, error the spread."""
    ns = sorted(n for n in pts if nmax is None or n <= nmax)
    C = [abs(pts[n]["gamma"])/scale/(n + 0.5)**2 for n in ns]
    A = [np.angle(pts[n]["gamma"])/np.pi for n in ns]
    fits = [(extrapolate(ns, C, p, m), extrapolate(ns, A, p, m), p)
            for p, m in itertools.product([(2,), (2, 4), (1, 2), (2, 3, 4)], nmin_list)
            if sum(n >= m for n in ns) >= len(p) + 3]
    ref = [f for f in fits if f[2] == (2, 4)][-1]
    Cs = [f[0] for f in fits]
    return ref[0], (max(Cs) - min(Cs))/2, ref[1]


def crossing(mu, phi):
    """|μ| where the path μ(t) crosses the direction arg μ = φ."""
    f = lambda t: np.angle(mu(t)) - phi
    ts = np.linspace(0, 1, 4001)
    for a, b in zip(ts, ts[1:]):
        fa, fb = f(a), f(b)
        if fa*fb < 0 and abs(fa - fb) < np.pi:
            for _ in range(80):
                m = (a + b)/2
                a, b = (a, m) if f(a)*f(m) <= 0 else (m, b)
            return abs(mu((a + b)/2))
    return None


if __name__ == "__main__":
    arc = paths.arc(1.0)
    q = store.load("branch_points/q.json")
    print("ℓ   n   R*_n        arg μ_c/π   θ_c/π    R*_n/(n+½)²   arc crosses at   carried by the arc")
    for ell in (2, 3, 4, 5):
        P = points(ell)
        for n, p in P.items():
            Rc = crossing(arc, np.angle(p["mu"])) or float("nan")
            print(f"{ell}  {n:2d}   {abs(p['mu']):9.5f}   {np.angle(p['mu'])/np.pi:+.5f}   {p['theta']:.5f}   "
                  f"{abs(p['mu'])/(n + 0.5)**2:.5f}       {Rc:7.4f}          {'yes' if Rc > abs(p['mu']) else 'no'}")
        # the arc meets the line of branch points at their mean direction for n = 4–8;
        # for ℓ = 2 the law is fitted below the special frequency only (n ≤ 7)
        phi = np.mean([np.angle(P[n]["mu"]) for n in P if 4 <= n <= 8])
        if ell == 2:
            # below the special frequency the law is not yet asymptotic: Table II quotes the mean for n = 4–7
            c = np.mean([abs(P[n]["mu"])/(n + 0.5)**2 for n in range(4, 8)])
            dc = None
        else:
            cg, dcg, _ = law(P, 1)          # fitted in γ = ℓ(ℓ+1)μ
            c, dc = cg/g0(ell), dcg/g0(ell)
        err = f" ± {dc:.5f}" if dc is not None else " (mean of n = 4–7)"
        print(f"ℓ={ell}: c_ℓ = {c:.5f}{err}, ℓ(ℓ+1) c_ℓ = {c*g0(ell):.4f}, c_ℓ/q_ℓ = {c/q[str(ell)]['q']:.4f}, "
              f"|μ_×| = {crossing(arc, phi):.4f}\n")
    M = points(None)
    if M:
        C, dC, A = law(M, 1)
        # for V = γ f/r² the scale is q = 4/γ, so c/q = C/4 and ε* = 2/√C, Eq. (qmodel)
        print(f"model V = γ f/r²: |γ_c| ≃ {C:.4f} (n + ½)² (± {dC:.4f}), arg γ_c → {A:.4f} π; "
              f"c/q = {C/4:.4f}, ε* = {2/np.sqrt(C):.3f}")
    print("\nTable I, crossing of the line of branch points of ℓ = 2 (mean direction of n = 4–8):")
    phi2 = np.mean([np.angle(points(2)[n]["mu"]) for n in range(4, 9)])
    for name, path in [("arc λ=1", paths.arc(1.0)), ("arc λ=2", paths.arc(2.0)), ("arc λ=4", paths.arc(4.0)),
                       ("deep R=10", paths.deep(10.0))]:
        print(f"  {name:10s} |μ_×| = {crossing(path, phi2):.4f}")
