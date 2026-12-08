"""Square-root branch points of the levels on the ray (Secs. IV, VI and Methods).

Stages, each skipping what is already on disk:
    bracket   half-turn bisection for ℓ = 2 (n = 1–10) and ℓ = 3–5 (n = 1–8), seed, Newton in double precision
    refine    Newton at 40 digits from each bracketed point, then at 55 digits from the 40-digit one
    extend    ℓ = 3–5 up to n = 20, seeds extrapolated from the three levels below; the model V = γ f/r²
              (ε = 0) for n = 1–20, seeded at n ≤ 8 by the points of ℓ = 5
    tests     n ≤ 10: the two zeros exchange on a loop of radius 0.005 in w; n > 10: the local square-root test
    large     ℓ = 6, 8, 10, 15, 20, 30, 50 for n = 1–12, chained in ε = 1/ℓ(ℓ+1) from the model and ℓ = 5, and the
              derivative dγ/dε at ε = 0 by the implicit-function theorem
    q         the constant q_ℓ = 2|V''|/V² of the peak of the potential, ℓ = 2–5

    python scripts/branch_points.py [stage ...] [--procs N]    → data/branch_points/
Rough run times on 10 cores: bracket 1.5 h, refine 15 min, extend 3 h, tests 1.5 h, large 40 min.
"""
import sys
from multiprocessing import Pool

import mpmath as mp

from qnmcontinuation import store
from qnmcontinuation.arith import MP
from qnmcontinuation.branch import Refiner, bracket, eps_of, extrapolate, loop_test, newton_fp, split_test
from qnmcontinuation.paths import g0

BRACKETED = {2: range(1, 11), 3: range(1, 9), 4: range(1, 9), 5: range(1, 9)}
NMAX = 20
LARGE = (50, 30, 20, 15, 10, 8, 6)
NMAX_LARGE = 12


def label(ell):
    return "model" if ell is None else f"l{ell}"


def name(ell, n):
    return f"branch_points/{label(ell)}/n{n:02d}.json"


def point(ell, n):
    d = store.load(name(ell, n))
    return store.from_cs(d["s"]), store.from_cs(d["w"])


def job_bracket(job):
    ell, n = job
    out = f"branch_points/brackets/l{ell}_n{n:02d}.json"
    if store.exists(out):
        return
    qnms = {r["n"]: complex(*r["s"]) for r in store.load("qnms.json")[str(ell)]}
    b = bracket(ell, n, qnms, 0.453*(n + 0.5)**2/g0(ell))
    s, w, info = newton_fp(eps_of(ell), b["seed_s"], b["seed_w"])
    mu = -complex(mp.exp(w))/g0(ell)
    b.update(seed_s=store.cj(b["seed_s"]), seed_w=store.cj(b["seed_w"]), s=store.cj(s), w=store.cj(w), **info)
    store.save(b, out)
    print(f"ℓ={ell} n={n:2d}: R* in ({b['R_lost']:.5f}, {b['R_carried']:.5f}), |μ_c| = {abs(mu):.5f}", flush=True)


def solve(ell, n, s0, w0, check=True):
    """Newton at 40 digits, then at 55 from the 40-digit point; stores both."""
    eps = eps_of(ell)
    s, w, info = Refiner(eps, 40).newton(s0, w0)
    rec = dict(ell=ell, n=n, s=store.cs(s), w=store.cs(w), it=info["it"], converged=info["converged"],
               res_W=info["res_W"], res_Ws=info["res_Ws"], a=store.cs(info["a"], 20), Ww=store.cs(info["Ww"], 20))
    if check:
        s55, w55, info55 = Refiner(eps, 55).newton(s, w)
        rec.update(s55=store.cs(s55, 55), w55=store.cs(w55, 55), diff=float(max(abs(s55 - s), abs(w55 - w))),
                   converged55=info55["converged"])
    store.save(rec, name(ell, n))
    gam = -mp.exp(w)
    print(f"{label(ell)} n={n:2d}: γ = {mp.nstr(gam, 15)}, θ/π = {float(s.imag/mp.pi):.6f}, "
          f"40 vs 55 digits {rec.get('diff', float('nan')):.1e}", flush=True)
    return rec


def job_refine(job):
    ell, n = job
    if store.exists(name(ell, n)):
        return
    b = store.load(f"branch_points/brackets/l{ell}_n{n:02d}.json")
    solve(ell, n, mp.mpc(*b["s"]), mp.mpc(*b["w"]))


def chain(ell):
    """Extend a chain in n; the model starts from the points of ℓ = 5 (the same w = ln(−γ))."""
    first = 1 if ell is None else max(BRACKETED[ell]) + 1
    for n in range(first, NMAX + 1):
        if store.exists(name(ell, n)):
            continue
        if ell is None and n <= max(BRACKETED[5]):
            s0, w0 = point(5, n)
        else:
            prev = [point(ell, k) for k in (n - 3, n - 2, n - 1)]
            s0, w0 = extrapolate([p[0] for p in prev]), extrapolate([p[1] for p in prev])
        rec = solve(ell, n, s0, w0)
        if rec["diff"] > 1e-12 or not rec["converged"]:
            print(f"{label(ell)} n={n}: not converged, chain stopped", flush=True)
            break


def job_tests(job):
    ell, n = job
    out = f"branch_points/tests/{label(ell)}_n{n:02d}.json"
    if store.exists(out) or not store.exists(name(ell, n)):
        return
    d = store.load(name(ell, n))
    mp.mp.dps = 40
    s, w = store.from_cs(d["s"]), store.from_cs(d["w"])
    a, Ww = store.from_cs(d["a"]), store.from_cs(d["Ww"])
    eps = eps_of(ell)
    rec = dict(ell=ell, n=n)
    if n <= 10:
        swap = loop_test(eps, s, w, a, Ww)
        if swap is None:
            swap = loop_test(eps, s, w, a, Ww, A=MP(25), hmax=0.01)
        rec["loop_exchange"] = swap
    else:
        rec["sqrt_spread"] = split_test(eps, s, w, a, Ww)
    store.save(rec, out)
    print(f"{label(ell)} n={n:2d}: {rec}", flush=True)


def job_large(n):
    known = {None: (0.0, *point(None, n)), 5: (1/30, *point(5, n))}
    for ell in LARGE:
        e = 1/g0(ell)
        if not store.exists(name(ell, n)):
            (e1, s1, w1), (e2, s2, w2) = sorted(known.values(), key=lambda p: abs(p[0] - e))[:2]
            t = (e - e1)/(e2 - e1)
            solve(ell, n, s1 + t*(s2 - s1), w1 + t*(w2 - w1), check=ell in (50, 10))
        known[ell] = (e, *point(ell, n))
    s, w = point(None, n)
    P = Refiner(0, 40)
    _, Ws, Wss, Ww, Wsw = P.stencil(s, w)
    d = mp.mpf("1e-10")
    Fp, Fm = Refiner(d, 40).stencil(s, w), Refiner(-d, 40).stencil(s, w)
    dW, dWs = (Fp[0] - Fm[0])/(2*d), (Fp[1] - Fm[1])/(2*d)
    dw = (-Ws*dWs + Wss*dW)/(Ws*Wsw - Ww*Wss)
    A = -mp.exp(w)*dw
    print(f"n={n}: dγ/dε at ε = 0 = {mp.nstr(A, 12)}", flush=True)
    return n, store.cs(A, 30)


def q_photon_sphere():
    mp.mp.dps = 30
    out = {}
    for ell in (2, 3, 4, 5):
        V = lambda r: (1 - 2/r)*(g0(ell)/r**2 - 6/r**3)
        rp = mp.findroot(lambda r: mp.diff(V, r), 3)
        q = 2*abs((1 - 2/rp)**2*mp.diff(V, rp, 2))/V(rp)**2
        out[str(ell)] = dict(r_peak=float(rp), q=float(q))
        print(f"ℓ={ell}: r_peak = {float(rp):.6f}, q = {float(q):.8f}", flush=True)
    store.save(out, "branch_points/q.json")


if __name__ == "__main__":
    args = sys.argv[1:]
    procs = 10
    if "--procs" in args:
        i = args.index("--procs")
        procs = int(args[i + 1])
        del args[i:i + 2]
    stages = args or ["q", "bracket", "refine", "extend", "tests", "large"]
    jobs = [(ell, n) for ell, ns in BRACKETED.items() for n in ns]
    if "q" in stages:
        q_photon_sphere()
    if "bracket" in stages:
        with Pool(procs) as pool:
            pool.map(job_bracket, sorted(jobs, key=lambda j: -j[1]), chunksize=1)
    if "refine" in stages:
        with Pool(procs) as pool:
            pool.map(job_refine, jobs, chunksize=1)
    if "extend" in stages:
        with Pool(4) as pool:
            pool.map(chain, [3, 4, 5, None], chunksize=1)
    if "tests" in stages:
        everything = [(ell, n) for ell in (2, 3, 4, 5, None) for n in range(1, NMAX + 1)]
        with Pool(procs) as pool:
            pool.map(job_tests, sorted(everything, key=lambda j: -j[1]), chunksize=1)
    if "large" in stages:
        with Pool(procs) as pool:
            res = pool.map(job_large, range(NMAX_LARGE, 0, -1), chunksize=1)
        store.save({str(n): A for n, A in sorted(res)}, "branch_points/derivative.json")
