"""The Regge–Wheeler and Zerilli equations as the pair V_RW,Z(μ, β) = μ(U² − u₀²) ∓ βU', ℓ = 2 (Sec. VII).

    taylor   E_n(β) at μ = −1, n = 0–6: the zero continued around circles |β| = ρ, 256 points, Taylor coefficients
             by the discrete Cauchy integral (FFT); the loop must close
    tracks   the mirror QNMs n = 0–7 of both equations followed along the Darboux path and along the ray, R = 4;
             end points classified against the bound states of the inverted wells
    split    along each Zerilli track that ends on a bound state, the relative distance from the Regge–Wheeler zero
             at the same couplings
    split40  the same along the Darboux path at every point of the tracks, with the couplings and both zeros at
             40 digits (Fig. 8(b)): on the curve the distance is then at the level of the arithmetic

    python scripts/zerilli.py [taylor|tracks|split|split40 ...]   → data/zerilli/{taylor,tracks,split,split40}.json
"""
import cmath
import math
import sys
from multiprocessing import Pool

import mpmath as mp
import numpy as np

from qnmcontinuation import leaver, store
from qnmcontinuation.arith import MP
from qnmcontinuation.paths import darboux_path, on_pair, ray_path
from qnmcontinuation.radial import darboux
from qnmcontinuation.roots import muller
from qnmcontinuation.sheets import lift
from qnmcontinuation.track import track
from qnmcontinuation.wells import SHAHZAD_VOLKEL, pair_bound_states

NPT = 256
RHOS = [0.6, 1.0, 1.25]
LEVELS = range(7)
R = 4.0
NMAX = 7
DMAX = 0.03
PATHS = {"darboux": darboux_path(R), "ray": ray_path(R)}
QNM_SEEDS = [0.3737-0.0890j, 0.3467-0.2739j, 0.3011-0.4783j, 0.2515-0.7051j, 0.2075-0.9468j, 0.1693-1.1956j,
             0.1415-1.4426j, 0.1263-1.6929j]


def taylor_start(n, rho):
    """Bound state n of the real well V(−1, ρ), continued in β along the real axis from the Regge–Wheeler end."""
    k0 = math.sqrt(-SHAHZAD_VOLKEL["rw"][n]) if n < 6 else 0.000464842725498433
    s = complex(math.log(k0), math.pi/2)
    for beta in np.linspace(-1.0, rho, 41):
        s, _ = muller(darboux(-1.0, beta).W, s, tol=1e-14)
    return s


def circle(job):
    n, rho = job
    s = taylor_start(n, rho)
    Es, ok = [], True
    for k in range(NPT + 1):
        beta = rho*cmath.exp(2j*math.pi*k/NPT)
        s1, info = muller(darboux(-1.0, beta).W, s, tol=1e-14)
        if abs(s1 - s) > 0.03 or not info["converged"]:
            # a jump or a failure: redo this point in eight substeps, which must land on the same zero
            sub = s
            for j in range(1, 9):
                sub, info = muller(darboux(-1.0, rho*cmath.exp(2j*math.pi*(k - 1 + j/8)/NPT)).W, sub, tol=1e-14)
            ok = ok and abs(sub - s1) < 1e-8
            s1 = sub
        s = s1
        Es.append(cmath.exp(2*s))
    E = np.array(Es[:-1])
    c = np.fft.fft(E)/NPT
    return dict(n=n, rho=rho, closes=float(abs(Es[-1] - Es[0])/abs(Es[0])), substeps_ok=ok,
                E=[store.cj(z) for z in E], coef=[store.cj(z) for z in c])


def leaver_qnms():
    out = []
    for n, w0 in enumerate(QNM_SEEDS):
        w, _ = muller(lambda w: leaver.cf(w, 6.0, -3.0, n=n, depth=6000), w0, tol=1e-14)
        out.append(complex(w))
    return out


def one_track(job):
    kind, family, n, s0, dmax = job
    log = track(on_pair(family, PATHS[kind]), s0, dmax=dmax, h0=0.02 if dmax >= DMAX else 0.01, tmax=2400)
    log["meta"] = dict(kind=kind, family=family, n=n, dmax=dmax)
    return log


def classify(end, kappas, tol=1e-8):
    w = complex(*end["omega"])
    if end["sheet"] == 0:
        for k, kap in enumerate(kappas):
            if abs(w - 1j*kap) < tol*(1 + kap):
                return f"B{k}"
    return f"S{end['sheet']}"


def tracks():
    q = leaver_qnms()
    jobs = [("darboux", fam, n, lift(-q[n].conjugate()), d) for d in (DMAX, DMAX/2) for fam in ("rw", "z")
            for n in range(NMAX + 1)]
    jobs += [("ray", fam, n, lift(-q[n].conjugate()), DMAX) for fam in ("rw", "z") for n in range(NMAX + 1)]
    with Pool(8) as pool:
        logs = pool.map(one_track, sorted(jobs, key=lambda j: -j[2]), chunksize=1)
    kappas = {f: pair_bound_states(f, NMAX + 2) for f in ("rw", "z")}
    for L in logs:
        m = L["meta"]
        m["fate"] = classify(L["end"], kappas[m["family"]]) if L["status"] == "done" else L["status"]
        w = complex(*L["end"]["omega"])
        print(f"{m['kind']:7s} dmax={m['dmax']:.3f} {m['family']:2s} n={m['n']}: {L['status']} {m['fate']} "
              f"ω = {w:.10f}", flush=True)
    store.save(dict(R=R, qnm=[store.cj(w) for w in q], kappa=kappas, logs=logs), "zerilli/tracks.json")


def split():
    D = store.load("zerilli/tracks.json")
    out = []
    for L in D["logs"]:
        m = L["meta"]
        if m["family"] != "z" or m["dmax"] < 0.02 or m["n"] > 6 or not m["fate"].startswith("B"):
            continue
        p = PATHS[m["kind"]]
        ts, ds = [], []
        for pt in L["points"][::2] + [L["points"][-1]]:
            sZ = complex(*pt["s"])
            sR, info = muller(darboux(*p(pt["t"]), "rw").W, sZ, tol=1e-14)
            if not info["converged"] or abs(sR - sZ) > 0.05:
                continue
            ts.append(pt["t"])
            ds.append(abs(cmath.exp(sZ) - cmath.exp(sR))/abs(cmath.exp(sR)))
        out.append(dict(kind=m["kind"], n=m["n"], t=ts, delta=ds))
        i34 = [i for i, t in enumerate(ts) if t <= 0.75]
        print(f"{m['kind']:7s} n={m['n']}: max δ for t ≤ 3/4 {max(ds[i] for i in i34):.1e}, δ(1) = {ds[-1]:.3e}",
              flush=True)
    store.save(out, "zerilli/split.json")


DPS = 40


def split40_level(L):
    """Relative distance |ω_Z − ω_RW|/|ω_RW| at every point of one Zerilli track, both zeros refined at DPS digits."""
    A = MP(DPS)
    p = PATHS["darboux"]
    ts, ds = [], []
    for pt in L["points"]:
        mu, beta = p(pt["t"], A)
        s0 = mp.mpc(*pt["s"])
        kw = dict(ds=mp.mpf("1e-8"), tol=10.0**(4 - DPS))
        sZ, iZ = muller(darboux(mu, beta, "z", A=A).W, s0, **kw)
        sR, iR = muller(darboux(mu, beta, "rw", A=A).W, sZ, **kw)
        # both refinements must stay on the zero followed in double precision
        if not (iZ["converged"] and iR["converged"]) or abs(sZ - s0) > 1e-8 or abs(sR - sZ) > 0.05:
            continue
        ts.append(pt["t"])
        ds.append(mp.nstr(abs(mp.exp(sZ) - mp.exp(sR))/abs(mp.exp(sR)), 8))
    return dict(kind="darboux", n=L["meta"]["n"], dps=DPS, t=ts, delta=ds, dropped=len(L["points"]) - len(ts))


def split40():
    D = store.load("zerilli/tracks.json")
    todo = [L for L in D["logs"] if L["meta"]["kind"] == "darboux" and L["meta"]["family"] == "z"
            and L["meta"]["dmax"] >= 0.02 and L["meta"]["n"] <= 6 and L["meta"]["fate"].startswith("B")]
    with Pool(len(todo)) as pool:
        out = pool.map(split40_level, sorted(todo, key=lambda L: -len(L["points"])), chunksize=1)
    out.sort(key=lambda r: r["n"])
    store.save(out, "zerilli/split40.json")
    for r in out:
        d = [float(x) for x in r["delta"]]
        on = [x for x, t in zip(d, r["t"]) if t <= 0.75]
        print(f"n={r['n']}: {len(d)} points ({r['dropped']} dropped), max δ for t ≤ 3/4 {max(on):.1e}, "
              f"δ(1) = {d[-1]:.6e}", flush=True)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["taylor", "tracks", "split", "split40"]
    if "taylor" in stages:
        with Pool(8) as pool:
            res = pool.map(circle, [(n, rho) for n in LEVELS for rho in RHOS], chunksize=1)
        store.save(res, "zerilli/taylor.json")
        for r in res:
            e = [complex(*z).real/r["rho"]**j for j, z in enumerate(r["coef"][:6])]
            print(f"n={r['n']} ρ={r['rho']}: closes {r['closes']:.1e}, e₀…e₅ = " +
                  " ".join(f"{v:+.4e}" for v in e), flush=True)
    if "tracks" in stages:
        tracks()
    if "split" in stages:
        split()
    if "split40" in stages:
        split40()
