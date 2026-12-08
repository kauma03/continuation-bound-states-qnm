"""The bound states n = 0–9 of the inverted ℓ = 2 well continued to the black hole along two paths (Sec. V).

    arc    the arc λ = 1 (from μ = −4, reached along the real axis from μ = −1)
    deep   μ: −1 → −10, half-turn at |μ| = 10, 10 → 1
    polish the end points of the deep path at 30 digits, against Leaver's continued fraction at 30 digits

    python scripts/l2_paths.py [arc|deep|polish ...]   → data/l2_paths/{arc,deep,qnm}.json
"""
import cmath
import sys
from multiprocessing import Pool

import mpmath as mp

from qnmcontinuation import leaver, paths, radial, store
from qnmcontinuation.arith import MP
from qnmcontinuation.roots import muller
from qnmcontinuation.track import DEFAULT, track
from qnmcontinuation.wells import inverted_bound_state

ELL = 2
LEVELS = range(10)
OPTS = dict(DEFAULT, tmax=600)


def leaver_qnm(n, s, depth=6000):
    q, _ = muller(lambda z: leaver.cf(cmath.exp(z), *paths.ray(ELL, 1.0), n=n, depth=depth), s)
    return cmath.exp(complex(q))


def row(n, log):
    s = complex(*log["points"][-1]["s"])
    w = cmath.exp(s)
    out = dict(n=n, status=log["status"], sheet=log["end"]["sheet"], fixed_pole=log["end"]["fixed_pole"],
               omega=store.cj(w), s=store.cj(s), events=log["events"],
               t=[p["t"] for p in log["points"]], traj=[p["s"] for p in log["points"]])
    if log["status"] == "done" and log["end"]["sheet"] == 0 and log["end"]["fixed_pole"] is None:
        out["err_leaver"] = abs(w - leaver_qnm(n, s))
    return out


def arc(n):
    start = track(paths.on_ray(ELL, paths.arc_start()), inverted_bound_state(n), **OPTS)
    assert start["status"] == "done"
    return row(n, track(paths.on_ray(ELL, paths.arc(1.0)), complex(*start["points"][-1]["s"]), **OPTS))


def deep(n):
    return row(n, track(paths.on_ray(ELL, paths.deep(10.0)), inverted_bound_state(n), **OPTS))


def polish():
    A = MP(30)
    out = []
    for r in store.load("l2_paths/deep.json"):
        if r["fixed_pole"] is not None:
            continue
        n, s0 = r["n"], mp.mpc(*r["s"])
        depth = 4000 if n <= 4 else 16000 if n <= 7 else 64000
        sW, _ = muller(radial.rw(*paths.ray(ELL, 1), A=A).W, s0, ds=mp.mpf("1e-6"), tol=1e-26)
        sL, _ = muller(lambda q: leaver.cf(mp.exp(q), *paths.ray(ELL, 1), n=n, depth=depth, A=A), s0,
                       ds=mp.mpf("1e-6"), tol=1e-26)
        wW, wL = mp.exp(sW), mp.exp(sL)
        out.append(dict(n=n, omega=mp.nstr(wW, 22), leaver=mp.nstr(wL, 22), diff=float(abs(wW - wL))))
        print(f"n={n}: ω = {mp.nstr(wW, 22)}  |W − Leaver| = {float(abs(wW - wL)):.1e}", flush=True)
    store.save(out, "l2_paths/qnm.json")


def report(name, rows):
    for r in rows:
        w = complex(*r["omega"])
        print(f"{name} n={r['n']}: {r['status']}, sheet {r['sheet']}, ω = {w:.10f}, "
              f"|Δ Leaver| = {r.get('err_leaver', float('nan')):.1e}", flush=True)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["arc", "deep", "polish"]
    for name, job in (("arc", arc), ("deep", deep)):
        if name in stages:
            with Pool(len(LEVELS)) as pool:
                rows = pool.map(job, LEVELS, chunksize=1)
            store.save(rows, f"l2_paths/{name}.json")
            report(name, rows)
    if "polish" in stages:
        polish()
